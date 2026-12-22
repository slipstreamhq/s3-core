//! Tokio HTTP/1.1 transport and clock adapter for [`s3_core::S3Client`].
//!
//! Pairs directly with [`s3_core`] and `actor-store-s3` so Tokio services and
//! `actors-tokio` shards read and write the exact same S3 bucket objects as
//! Linux `io_uring` Glommio (`glommio-object-store`) and bare-metal UEFI
//! (`glommio-metal-net::S3Client`).

#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    time::Duration,
};

pub use s3_core::{
    HttpMethod, ObjectStore, ObjectStoreError, PutCondition, S3Client, S3Clock, S3CoreConfig,
    S3HttpClient, S3HttpRequest, S3HttpResponse,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    time,
};

/// Tokio [`S3Clock`] using [`tokio::time::sleep`] and [`std::time::SystemTime`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TokioS3Clock;

impl S3Clock for TokioS3Clock {
    async fn sleep(&self, duration: Duration) {
        time::sleep(duration).await;
    }
}

/// Pure-Rust HTTP/1.1 [`S3HttpClient`] over [`tokio::net::TcpStream`].
///
/// Enforces `req.timeout`, `req.max_response_bytes`, disables automatic
/// redirects, and supports both `Content-Length` and `Transfer-Encoding: chunked`
/// responses (returning empty bodies for `HEAD`, `204`, and `304`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TokioS3HttpClient;

impl TokioS3HttpClient {
    /// Creates a new [`TokioS3HttpClient`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// Convenience constructor building a Tokio-backed [`S3Client`] from [`S3CoreConfig`].
pub fn s3_client_tokio(
    config: S3CoreConfig,
) -> Result<S3Client<TokioS3HttpClient, TokioS3Clock>, ObjectStoreError> {
    S3Client::new(config, TokioS3HttpClient::new(), TokioS3Clock)
}

fn parse_http_url(url: &str) -> Result<(String, u16, String, String), ObjectStoreError> {
    let Some(rest) = url.strip_prefix("http://") else {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "TokioS3HttpClient currently supports http:// endpoints (got `{url}`)"
        )));
    };
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "missing host authority in URL `{url}`"
        )));
    }
    let (host, port) = if authority.starts_with('[') {
        let close = authority.find(']').ok_or_else(|| {
            ObjectStoreError::InvalidConfig(format!("invalid IPv6 host in `{url}`"))
        })?;
        let h = &authority[1..close];
        let after = &authority[close + 1..];
        let p = if let Some(ps) = after.strip_prefix(':') {
            ps.parse::<u16>().map_err(|_| {
                ObjectStoreError::InvalidConfig(format!("invalid port `{ps}` in `{url}`"))
            })?
        } else {
            80
        };
        (h.to_owned(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps.parse::<u16>().map_err(|_| {
            ObjectStoreError::InvalidConfig(format!("invalid port `{ps}` in `{url}`"))
        })?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), 80)
    };
    Ok((host, port, authority.to_owned(), path_and_query.to_owned()))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn decode_chunked(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, ObjectStoreError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let rem = &raw[pos..];
        let Some(crlf) = rem.windows(2).position(|w| w == b"\r\n") else {
            return Err(ObjectStoreError::CorruptData(String::from(
                "truncated chunked HTTP response",
            )));
        };
        let line = std::str::from_utf8(&rem[..crlf])
            .map_err(|_| ObjectStoreError::CorruptData(String::from("non-UTF8 chunk size")))?;
        let hex = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16).map_err(|_| {
            ObjectStoreError::CorruptData(format!("invalid chunk size `{hex}`"))
        })?;
        pos += crlf + 2;
        if size == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(size) > max_bytes {
            return Err(ObjectStoreError::CorruptData(format!(
                "chunked response exceeds max_response_bytes ({max_bytes})"
            )));
        }
        if pos + size + 2 > raw.len() {
            return Err(ObjectStoreError::CorruptData(String::from(
                "truncated chunk body",
            )));
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size + 2;
    }
}

async fn send_once(req: S3HttpRequest) -> Result<S3HttpResponse, ObjectStoreError> {
    let (host, port, authority, target) = parse_http_url(&req.url)?;
    let mut stream = TcpStream::connect((host.as_str(), port))
        .await
        .map_err(ObjectStoreError::from)?;
    let _ = stream.set_nodelay(true);

    let mut head = String::with_capacity(256);
    let _ = write!(head, "{} {target} HTTP/1.1\r\n", req.method.as_str());
    let mut has_host = false;
    let mut has_cl = false;
    let mut has_conn = false;
    for (k, v) in &req.headers {
        if k.eq_ignore_ascii_case("host") {
            has_host = true;
        } else if k.eq_ignore_ascii_case("content-length") {
            has_cl = true;
        } else if k.eq_ignore_ascii_case("connection") {
            has_conn = true;
        }
        let _ = write!(head, "{k}: {v}\r\n");
    }
    if !has_host {
        let _ = write!(head, "host: {authority}\r\n");
    }
    if !has_cl && (!req.body.is_empty() || matches!(req.method, HttpMethod::Put | HttpMethod::Post))
    {
        let _ = write!(head, "content-length: {}\r\n", req.body.len());
    }
    if !has_conn {
        head.push_str("connection: close\r\n");
    }
    head.push_str("\r\n");

    stream
        .write_all(head.as_bytes())
        .await
        .map_err(ObjectStoreError::from)?;
    if !req.body.is_empty() {
        stream
            .write_all(&req.body)
            .await
            .map_err(ObjectStoreError::from)?;
    }

    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(end) = find_header_end(&buf) {
            break end;
        }
        if buf.len() > s3_core::MAX_HTTP_HEADER_BYTES {
            return Err(ObjectStoreError::CorruptData(String::from(
                "HTTP response headers exceeded limit",
            )));
        }
        let n = stream.read(&mut tmp).await.map_err(ObjectStoreError::from)?;
        if n == 0 {
            return Err(ObjectStoreError::Transient(String::from(
                "unexpected EOF reading HTTP response headers",
            )));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let header_str = std::str::from_utf8(&buf[..header_end - 4]).map_err(|_| {
        ObjectStoreError::CorruptData(String::from("invalid UTF-8 in HTTP response headers"))
    })?;
    let mut lines = header_str.split("\r\n");
    let status_line = lines.next().ok_or_else(|| {
        ObjectStoreError::CorruptData(String::from("missing HTTP response status line"))
    })?;
    let status: u16 = status_line
        .split_ascii_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            ObjectStoreError::CorruptData(format!("malformed HTTP status line `{status_line}`"))
        })?;

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    if req.method == HttpMethod::Head || status == 204 || status == 304 {
        return Ok(S3HttpResponse {
            status,
            headers,
            body: Vec::new(),
        });
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let content_length = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok());

    let mut body = buf.split_off(header_end);
    if let Some(cl) = content_length {
        if cl > req.max_response_bytes {
            return Err(ObjectStoreError::CorruptData(format!(
                "response Content-Length {cl} exceeds max_response_bytes {}",
                req.max_response_bytes
            )));
        }
        while body.len() < cl {
            let n = stream.read(&mut tmp).await.map_err(ObjectStoreError::from)?;
            if n == 0 {
                return Err(ObjectStoreError::Transient(String::from(
                    "unexpected EOF reading HTTP response body",
                )));
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body.truncate(cl);
    } else {
        loop {
            if body.len() > req.max_response_bytes.saturating_add(4096) {
                return Err(ObjectStoreError::CorruptData(format!(
                    "response body exceeded max_response_bytes {}",
                    req.max_response_bytes
                )));
            }
            let n = stream.read(&mut tmp).await.map_err(ObjectStoreError::from)?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        if is_chunked {
            body = decode_chunked(&body, req.max_response_bytes)?;
        }
    }

    Ok(S3HttpResponse {
        status,
        headers,
        body,
    })
}

impl S3HttpClient for TokioS3HttpClient {
    async fn send(&self, req: S3HttpRequest) -> Result<S3HttpResponse, ObjectStoreError> {
        let timeout = req.timeout;
        match time::timeout(timeout, send_once(req)).await {
            Ok(res) => res,
            Err(_) => Err(ObjectStoreError::Transient(String::from(
                "Tokio S3 HTTP request timed out",
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use actor_core::{Codec, CodecError, StateStore, StateStoreError, StoredState};
    use actor_store_s3::{S3StoreBundle, S3StoreConfig};
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    #[derive(Clone, Copy)]
    struct StrCodec;
    impl Codec<String> for StrCodec {
        fn encode(&self, value: &String, out: &mut Vec<u8>) -> Result<(), CodecError> {
            out.extend_from_slice(value.as_bytes());
            Ok(())
        }
        fn decode(&self, bytes: &[u8]) -> Result<String, CodecError> {
            std::str::from_utf8(bytes)
                .map(str::to_owned)
                .map_err(|_| CodecError::new("utf8"))
        }
    }

    #[tokio::test]
    async fn tokio_s3_client_and_actor_store_s3_conditional_put_loopback() {
        type MockBucket = BTreeMap<String, (String, Vec<u8>)>;
        let objects: Arc<Mutex<MockBucket>> = Arc::new(Mutex::new(BTreeMap::new()));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let store_map = Arc::clone(&objects);
        let server = tokio::spawn(async move {
            let mut ver = 0u64;
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let hdr_end = loop {
                    if let Some(p) = find_header_end(&raw) {
                        break p;
                    }
                    let n = sock.read(&mut tmp).await.unwrap();
                    if n == 0 {
                        break 0;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                };
                if hdr_end == 0 {
                    continue;
                }
                let head = std::str::from_utf8(&raw[..hdr_end - 4]).unwrap();
                let mut lines = head.split("\r\n");
                let req_line = lines.next().unwrap();
                let mut parts = req_line.split_ascii_whitespace();
                let method = parts.next().unwrap().to_owned();
                let path = parts.next().unwrap().to_owned();
                let mut hdrs = BTreeMap::new();
                for l in lines {
                    if let Some((k, v)) = l.split_once(':') {
                        hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
                    }
                }
                let cl: usize = hdrs
                    .get("content-length")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                let mut body = raw.split_off(hdr_end);
                while body.len() < cl {
                    let n = sock.read(&mut tmp).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    body.extend_from_slice(&tmp[..n]);
                }
                body.truncate(cl);

                let (status_line, resp_etag, resp_body): (&str, Option<String>, Vec<u8>) = {
                    let mut map = store_map.lock().unwrap();
                    match method.as_str() {
                        "PUT" => {
                            let if_none = hdrs.get("if-none-match").map(String::as_str);
                            let if_match = hdrs.get("if-match").map(|s| s.trim_matches('"'));
                            if if_none == Some("*") && map.contains_key(&path) {
                                (
                                    "412 Precondition Failed",
                                    None,
                                    b"<Error><Code>PreconditionFailed</Code></Error>".to_vec(),
                                )
                            } else if let Some(want) = if_match {
                                match map.get(&path) {
                                    Some((cur, _)) if cur == want => {
                                        ver += 1;
                                        let et = format!("etag-{ver}");
                                        map.insert(path, (et.clone(), body));
                                        ("200 OK", Some(et), Vec::new())
                                    }
                                    _ => (
                                        "412 Precondition Failed",
                                        None,
                                        b"<Error><Code>PreconditionFailed</Code></Error>".to_vec(),
                                    ),
                                }
                            } else {
                                ver += 1;
                                let et = format!("etag-{ver}");
                                map.insert(path, (et.clone(), body));
                                ("200 OK", Some(et), Vec::new())
                            }
                        }
                        "GET" => match map.get(&path) {
                            Some((et, data)) => ("200 OK", Some(et.clone()), data.clone()),
                            None => (
                                "404 Not Found",
                                None,
                                b"<Error><Code>NoSuchKey</Code></Error>".to_vec(),
                            ),
                        },
                        "DELETE" => {
                            map.remove(&path);
                            ("204 No Content", None, Vec::new())
                        }
                        _ => ("405 Method Not Allowed", None, Vec::new()),
                    }
                };
                let mut out = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    resp_body.len()
                );
                if let Some(et) = resp_etag {
                    let _ = write!(out, "ETag: \"{et}\"\r\n");
                }
                out.push_str("\r\n");
                let _ = sock.write_all(out.as_bytes()).await;
                if !resp_body.is_empty() {
                    let _ = sock.write_all(&resp_body).await;
                }
            }
        });

        let cfg = S3CoreConfig::new(
            format!("http://127.0.0.1:{}", addr.port()),
            "demo-bucket",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        )
        .with_region("eu-north-1")
        .with_virtual_host_style(false);

        let client = s3_client_tokio(cfg).unwrap();
        let bundle = S3StoreBundle::new(client, S3StoreConfig::new("wallets"));
        let store = bundle.state_store_with_codec::<String, String, _>(StrCodec);

        let id = String::from("alice");
        assert_eq!(store.load(&id).await.unwrap(), None);
        let v1 = store.save(&id, &String::from("100"), None).await.unwrap();
        assert_eq!(v1, 1);
        assert_eq!(
            store.load(&id).await.unwrap(),
            Some(StoredState::new(String::from("100"), 1))
        );
        let v2 = store
            .save(&id, &String::from("250"), Some(1))
            .await
            .unwrap();
        assert_eq!(v2, 2);
        let stale = store
            .save(&id, &String::from("999"), Some(1))
            .await
            .unwrap_err();
        assert_eq!(
            stale,
            StateStoreError::VersionConflict {
                expected: Some(1),
                actual: Some(2)
            }
        );

        server.abort();
    }
}
