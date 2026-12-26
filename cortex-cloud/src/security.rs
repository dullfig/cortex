//! Who may call the server, and over what: bearer-token auth, built-in TLS,
//! and the startup rule that keeps a remote listener from being open.
//!
//! - `--api-key-file`: every route then requires `Authorization: Bearer
//!   <key>`, compared in constant time; anything else is a 401.
//! - `--tls-cert` / `--tls-key`: PEM files (e.g. from a domain CA); the
//!   server then speaks HTTPS only.
//! - A listener that is not on loopback must have both, unless
//!   `--behind-proxy` says a proxy in front provides them (the Docker
//!   deploy's Caddy). Otherwise the server refuses to start.

use std::net::IpAddr;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;

/// Shortest key accepted: 16 characters.
pub(crate) const MIN_KEY_LEN: usize = 16;

/// Reads the bearer key from `path`: the file's content with surrounding
/// whitespace removed. Kept in a file so it never shows in a process list.
pub(crate) fn load_api_key(path: &str) -> Result<Arc<str>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("--api-key-file {path}: {e}"))?;
    let key = raw.trim();
    if key.chars().count() < MIN_KEY_LEN {
        return Err(format!("--api-key-file {path}: the key must be at least {MIN_KEY_LEN} characters"));
    }
    if key.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(format!("--api-key-file {path}: the key must not contain whitespace or control characters"));
    }
    Ok(Arc::from(key))
}

/// Whether `bind` only accepts connections from this machine.
pub(crate) fn is_loopback(bind: &str) -> bool {
    bind.eq_ignore_ascii_case("localhost") || bind.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// The startup rule: a non-loopback listener needs TLS and a key. A proxy
/// in front (`--behind-proxy`) waives only TLS, which it terminates; the
/// key is still checked here, so publishing the port by mistake (e.g.
/// `docker run -p 8100:8100`) never opens an unauthenticated server
/// (audit 2026-12-25). `Err` names what is missing.
pub(crate) fn check_exposure(bind: &str, tls: bool, auth: bool, behind_proxy: bool) -> Result<(), String> {
    if is_loopback(bind) {
        return Ok(());
    }
    let mut missing = Vec::new();
    if !tls && !behind_proxy {
        missing.push("TLS (--tls-cert and --tls-key)");
    }
    if !auth {
        missing.push("a bearer key (--api-key-file)");
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "refusing to listen on {bind} without {}: content would cross the network unprotected. \
             Bind 127.0.0.1 or provide them (--behind-proxy waives TLS when a proxy in front terminates it; \
             the key is still required)",
            missing.join(" and ")
        ))
    }
}

/// Constant-time equality of two byte strings (length is not secret).
fn same(a: &[u8], b: &[u8]) -> bool {
    use subtle::ConstantTimeEq;
    a.len() == b.len() && bool::from(a.ct_eq(b))
}

/// Whether an `Authorization` header value carries `key` as a bearer token.
pub(crate) fn bearer_matches(header_value: Option<&str>, key: &str) -> bool {
    let Some(v) = header_value else { return false };
    let Some((scheme, token)) = v.split_once(' ') else { return false };
    scheme.eq_ignore_ascii_case("bearer") && same(token.trim().as_bytes(), key.as_bytes())
}

/// Whether an HTTP `Host` header refers to loopback (protects unauthenticated
/// `127.0.0.1` servers against browser DNS-rebinding attacks).
pub(crate) fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    if host.is_empty() {
        return false;
    }
    // Bracketed IPv6 literal, optionally with :port (e.g. `[::1]:8080`).
    if let Some(rest) = host.strip_prefix('[') {
        let Some((ip_part, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() {
            let Some(port) = after.strip_prefix(':') else { return false };
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
        }
        return ip_part.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    }
    // Unbracketed hostname or IPv4, optionally with :port.
    let name = match host.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => host,
    };
    name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Middleware mounted on unauthenticated loopback listeners: rejects requests
/// carrying a non-loopback `Host` header (DNS-rebinding defense).
pub(crate) async fn require_loopback_host(req: Request, next: Next) -> Response {
    if let Some(host_val) = req.headers().get(header::HOST) {
        let ok = host_val.to_str().ok().is_some_and(is_loopback_host);
        if !ok {
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({
                    "error": {
                        "type": "invalid_host",
                        "message": "refusing non-loopback Host header on unauthenticated loopback listener",
                    }
                })),
            )
                .into_response();
        }
    }
    next.run(req).await
}

/// Baseline HTTP security headers on every response.
pub(crate) async fn security_headers(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::X_FRAME_OPTIONS,
        header::HeaderValue::from_static("DENY"),
    );
    resp
}

/// Middleware: 401 unless the request carries the configured bearer key.
pub(crate) async fn require_bearer(State(key): State<Arc<str>>, req: Request, next: Next) -> Response {
    let value = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok());
    if bearer_matches(value, &key) {
        return next.run(req).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(serde_json::json!({
            "error": {"type": "unauthorized", "message": "missing or wrong bearer token"}
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_binds() {
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("::1"));
        assert!(is_loopback("localhost"));
        assert!(!is_loopback("0.0.0.0"));
        assert!(!is_loopback("192.168.1.20"));
        assert!(!is_loopback("::"));
    }

    #[test]
    fn remote_listeners_need_tls_and_a_key() {
        assert!(check_exposure("127.0.0.1", false, false, false).is_ok());
        assert!(check_exposure("0.0.0.0", true, true, false).is_ok());
        assert!(check_exposure("0.0.0.0", false, true, true).is_ok(), "behind a proxy, with a key");
        // A proxy waives TLS, never the key.
        let e = check_exposure("0.0.0.0", false, false, true).unwrap_err();
        assert!(e.contains("bearer") && !e.contains("TLS ("), "{e}");
        let e = check_exposure("0.0.0.0", false, true, false).unwrap_err();
        assert!(e.contains("TLS") && !e.contains("bearer"), "{e}");
        let e = check_exposure("10.0.0.5", true, false, false).unwrap_err();
        assert!(e.contains("bearer") && !e.contains("TLS ("), "{e}");
    }

    #[test]
    fn bearer_check() {
        let key = "s3cret-key-0123456789";
        assert!(bearer_matches(Some("Bearer s3cret-key-0123456789"), key));
        assert!(bearer_matches(Some("bearer s3cret-key-0123456789"), key));
        assert!(!bearer_matches(Some("Bearer s3cret-key-012345678"), key));
        assert!(!bearer_matches(Some("Basic s3cret-key-0123456789"), key));
        assert!(!bearer_matches(Some("s3cret-key-0123456789"), key));
        assert!(!bearer_matches(None, key));
    }

    #[test]
    fn loopback_host_header_check() {
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("localhost:8080"));
        assert!(is_loopback_host("LOCALHOST:8100"));
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.1:8080"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("[::1]:8080"));
        assert!(!is_loopback_host("evil.example.com"));
        assert!(!is_loopback_host("evil.example.com:8080"));
        assert!(!is_loopback_host("localhost.evil.com:8080"));
        assert!(!is_loopback_host("192.168.1.5:8080"));
        assert!(!is_loopback_host(""));
    }

    #[test]
    fn key_file_rules() {
        let dir = std::env::temp_dir();
        let short = dir.join("cortex-key-short.txt");
        std::fs::write(&short, "tooshort\n").unwrap();
        assert!(load_api_key(short.to_str().unwrap()).is_err());
        let good = dir.join("cortex-key-good.txt");
        std::fs::write(&good, "  abcdefghijklmnop0123  \r\n").unwrap();
        assert_eq!(&*load_api_key(good.to_str().unwrap()).unwrap(), "abcdefghijklmnop0123");
        let spaced = dir.join("cortex-key-spaced.txt");
        std::fs::write(&spaced, "abcdefgh ijklmnop0123").unwrap();
        assert!(load_api_key(spaced.to_str().unwrap()).is_err());
        for p in [short, good, spaced] {
            let _ = std::fs::remove_file(p);
        }
    }
}
