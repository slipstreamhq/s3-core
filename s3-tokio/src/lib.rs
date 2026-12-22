//! Tokio HTTP/1.1 + optional TLS 1.3 (`tls` feature) and AWS credential chain
//! (`cloud-auth` feature) adapter for [`s3_core::S3Client`].
//!
//! Pairs directly with [`s3_core`] and `actor-store-s3` so Tokio services and
//! `actors-tokio` shards read and write the exact same S3 bucket objects as
//! Linux `io_uring` Glommio (`glommio-object-store`) and bare-metal UEFI
//! (`glommio-metal-net::S3Client`).

#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

use std::{collections::BTreeMap, fmt, fmt::Write as _, time::Duration};
#[cfg(feature = "tls")]
use std::sync::Arc;

#[cfg(feature = "cloud-auth")]
pub use s3_core::cloud_auth::{
    AuthClock, AuthHttpClient, AuthHttpRequest, AuthHttpResponse, AwsAuthConfig, AwsCredentials,
    AwsCredentialsBackend, AwsCredentialsClient, AwsTokenRefresher,
    aws_credentials_reader_to_s3_provider, aws_credentials_to_s3_provider,
};
pub use s3_core::{
    HttpMethod, ObjectStore, ObjectStoreError, PutCondition, S3Client, S3Clock, S3CoreConfig,
    S3HttpClient, S3HttpRequest, S3HttpResponse,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    net::TcpStream,
    time,
};

const MAX_INTERIM_RESPONSES: usize = 4;

/// Tokio [`S3Clock`] using [`tokio::time::sleep`] and [`std::time::SystemTime`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TokioS3Clock;

impl S3Clock for TokioS3Clock {
    async fn sleep(&self, duration: Duration) {
        time::sleep(duration).await;
    }
}

#[cfg(feature = "cloud-auth")]
impl AuthClock for TokioS3Clock {
    #[inline]
    fn monotonic_now(&self) -> Duration {
        cloud_auth_core::StdClock.monotonic_now()
    }

    #[inline]
    fn unix_now_secs(&self) -> u64 {
        cloud_auth_core::StdClock.unix_now_secs()
    }
}

/// Pure-Rust HTTP/1.1 (+ optional TLS 1.3) [`S3HttpClient`] over Tokio TCP/TLS.
///
/// Enforces `req.timeout`, `req.max_response_bytes`, header CRLF/NUL injection
/// rejection, zero automatic redirects, `1xx` interim response skipping,
/// duplicate response header joining, and incremental `Transfer-Encoding: chunked`
/// decoding (without waiting for peer EOF).
#[derive(Clone, Default)]
pub struct TokioS3HttpClient {
    #[cfg(feature = "tls")]
    tls_connector: Option<tokio_rustls::TlsConnector>,
}

impl fmt::Debug for TokioS3HttpClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(feature = "tls")]
        let has_custom_tls = self.tls_connector.is_some();
        #[cfg(not(feature = "tls"))]
        let has_custom_tls = false;
        f.debug_struct("TokioS3HttpClient")
            .field("has_custom_tls", &has_custom_tls)
            .finish()
    }
}

impl TokioS3HttpClient {
    /// Creates a new [`TokioS3HttpClient`] supporting `http://` (and `https://`
    /// with WebPKI root certificates when the `tls` feature is enabled).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "tls")]
            tls_connector: None,
        }
    }

    /// Creates a [`TokioS3HttpClient`] using a custom `rustls::ClientConfig` for
    /// `https://` connections (for example private CAs or loopback tests).
    #[cfg(feature = "tls")]
    #[must_use]
    pub fn with_tls_config(tls_config: Arc<rustls::ClientConfig>) -> Self {
        Self {
            tls_connector: Some(tokio_rustls::TlsConnector::from(tls_config)),
        }
    }
}

/// Convenience constructor building a Tokio-backed [`S3Client`] from [`S3CoreConfig`].
pub fn s3_client_tokio(
    config: S3CoreConfig,
) -> Result<S3Client<TokioS3HttpClient, TokioS3Clock>, ObjectStoreError> {
    S3Client::new(config, TokioS3HttpClient::new(), TokioS3Clock)
}

/// Convenience constructor building a Tokio-backed [`S3Client`] wired to an
/// [`AwsCredentialsClient`] for dynamic IMDSv2 / ECS / IRSA / STS credentials
/// and automatic reactive `ExpiredToken` refresh.
#[cfg(feature = "cloud-auth")]
pub fn s3_client_tokio_with_aws_auth(
    config: S3CoreConfig,
    http: TokioS3HttpClient,
    aws: AwsCredentialsClient<TokioS3HttpClient, TokioS3Clock>,
) -> Result<
    S3Client<TokioS3HttpClient, TokioS3Clock, AwsTokenRefresher<TokioS3HttpClient, TokioS3Clock>>,
    ObjectStoreError,
> {
    let provider = aws_credentials_to_s3_provider(&aws);
    let config = config.with_credentials_provider(provider);
    let refresher = AwsTokenRefresher::new(aws);
    S3Client::with_refresher(config, http, TokioS3Clock, refresher)
}

#[cfg(feature = "tls")]
fn default_webpki_tls_connector() -> Result<tokio_rustls::TlsConnector, ObjectStoreError> {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| ObjectStoreError::InvalidConfig(format!("TLS protocol setup failed: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(tokio_rustls::TlsConnector::from(Arc::new(cfg)))
}

struct ParsedHttpUrl {
    is_https: bool,
    host: String,
    port: u16,
    authority: String,
    target: String,
}

fn parse_http_url(url: &str) -> Result<ParsedHttpUrl, ObjectStoreError> {
    if url.is_empty() || url.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'#') {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "invalid URL `{url}`: contains whitespace, control bytes, or fragment"
        )));
    }
    let (is_https, default_port, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, 443u16, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, 80u16, r)
    } else {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "TokioS3HttpClient requires http:// or https:// endpoint (got `{url}`)"
        )));
    };
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let tail = &rest[authority_end..];
    if authority.is_empty() || authority.contains('@') {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "missing or invalid host authority in URL `{url}`"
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
        } else if after.is_empty() {
            default_port
        } else {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid authority `{authority}` in `{url}`"
            )));
        };
        (h.to_owned(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps.parse::<u16>().map_err(|_| {
            ObjectStoreError::InvalidConfig(format!("invalid port `{ps}` in `{url}`"))
        })?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    if host.is_empty() || port == 0 {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "empty host or zero port in URL `{url}`"
        )));
    }
    let target = if tail.is_empty() {
        String::from("/")
    } else if tail.starts_with('?') {
        format!("/{tail}")
    } else {
        tail.to_owned()
    };
    Ok(ParsedHttpUrl {
        is_https,
        host,
        port,
        authority: authority.to_owned(),
        target,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

fn validate_outbound_headers(headers: &[(String, String)]) -> Result<(), ObjectStoreError> {
    for (k, v) in headers {
        if k.is_empty()
            || !k
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid HTTP request header name `{k}`"
            )));
        }
        if v.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "HTTP request header `{k}` contains forbidden CR/LF/NUL bytes"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkStep {
    SizeLine,
    Data(usize),
    DataCrLf,
    Trailers,
}

struct ChunkDecoder {
    step: ChunkStep,
    max_bytes: usize,
    out: Vec<u8>,
}

impl ChunkDecoder {
    fn new(max_bytes: usize) -> Self {
        Self {
            step: ChunkStep::SizeLine,
            max_bytes,
            out: Vec::new(),
        }
    }

    /// Consumes as much of `raw` as possible, returning `Ok(true)` once the
    /// final zero-length chunk and trailing CRLF/trailers have been consumed.
    fn advance(&mut self, raw: &mut Vec<u8>) -> Result<bool, ObjectStoreError> {
        let mut pos = 0usize;
        let res = loop {
            match self.step {
                ChunkStep::SizeLine => {
                    let Some(line_end) = find_crlf(&raw[pos..]) else {
                        if raw.len().saturating_sub(pos) > 4096 {
                            break Err(ObjectStoreError::CorruptData(String::from(
                                "chunk size line too long",
                            )));
                        }
                        break Ok(false);
                    };
                    let line = std::str::from_utf8(&raw[pos..pos + line_end]).map_err(|_| {
                        ObjectStoreError::CorruptData(String::from("non-UTF8 chunk size"))
                    })?;
                    let hex = line.split(';').next().unwrap_or("").trim();
                    if hex.is_empty() {
                        break Err(ObjectStoreError::CorruptData(String::from(
                            "empty chunk size",
                        )));
                    }
                    let size = usize::from_str_radix(hex, 16).map_err(|_| {
                        ObjectStoreError::CorruptData(format!("invalid chunk size `{hex}`"))
                    })?;
                    pos += line_end + 2;
                    if size == 0 {
                        self.step = ChunkStep::Trailers;
                    } else {
                        let projected = self.out.len().checked_add(size).ok_or_else(|| {
                            ObjectStoreError::CorruptData(String::from("chunk size overflow"))
                        })?;
                        if projected > self.max_bytes {
                            break Err(ObjectStoreError::CorruptData(format!(
                                "chunked response exceeds max_response_bytes ({})",
                                self.max_bytes
                            )));
                        }
                        self.step = ChunkStep::Data(size);
                    }
                }
                ChunkStep::Data(rem) => {
                    let avail = raw.len().saturating_sub(pos);
                    if avail == 0 {
                        break Ok(false);
                    }
                    let take = rem.min(avail);
                    self.out.extend_from_slice(&raw[pos..pos + take]);
                    pos += take;
                    if rem == take {
                        self.step = ChunkStep::DataCrLf;
                    } else {
                        self.step = ChunkStep::Data(rem - take);
                        break Ok(false);
                    }
                }
                ChunkStep::DataCrLf => {
                    if raw.len().saturating_sub(pos) < 2 {
                        break Ok(false);
                    }
                    if &raw[pos..pos + 2] != b"\r\n" {
                        break Err(ObjectStoreError::CorruptData(String::from(
                            "missing CRLF after chunk payload",
                        )));
                    }
                    pos += 2;
                    self.step = ChunkStep::SizeLine;
                }
                ChunkStep::Trailers => {
                    let rem = &raw[pos..];
                    if rem.starts_with(b"\r\n") {
                        pos += 2;
                        break Ok(true);
                    }
                    if let Some(end) = find_header_end(rem) {
                        pos += end;
                        break Ok(true);
                    }
                    if rem.len() > s3_core::MAX_HTTP_HEADER_BYTES {
                        break Err(ObjectStoreError::CorruptData(String::from(
                            "chunked trailers exceeded header limit",
                        )));
                    }
                    break Ok(false);
                }
            }
        };
        if pos > 0 {
            raw.drain(..pos);
        }
        res
    }
}

async fn send_on_stream<S>(
    stream: &mut S,
    parsed: &ParsedHttpUrl,
    req: S3HttpRequest,
) -> Result<S3HttpResponse, ObjectStoreError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    validate_outbound_headers(&req.headers)?;

    let mut head = String::with_capacity(256);
    let _ = write!(head, "{} {} HTTP/1.1\r\n", req.method.as_str(), parsed.target);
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
        let _ = write!(head, "host: {}\r\n", parsed.authority);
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
    stream.flush().await.map_err(ObjectStoreError::from)?;

    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 8192];
    let mut interim_seen = 0usize;

    let (status, headers, content_length, is_chunked) = loop {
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
        let mut status_parts = status_line.split_ascii_whitespace();
        let version = status_parts.next().unwrap_or("");
        if !version.starts_with("HTTP/1.") {
            return Err(ObjectStoreError::CorruptData(format!(
                "unsupported HTTP response version `{version}`"
            )));
        }
        let code_str = status_parts.next().ok_or_else(|| {
            ObjectStoreError::CorruptData(format!("malformed HTTP status line `{status_line}`"))
        })?;
        if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ObjectStoreError::CorruptData(format!(
                "invalid HTTP status code `{code_str}`"
            )));
        }
        let status: u16 = code_str.parse().map_err(|_| {
            ObjectStoreError::CorruptData(format!("malformed HTTP status line `{status_line}`"))
        })?;

        let mut headers: BTreeMap<String, String> = BTreeMap::new();
        let mut content_length: Option<usize> = None;
        let mut is_chunked = false;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let (raw_k, raw_v) = line.split_once(':').ok_or_else(|| {
                ObjectStoreError::CorruptData(String::from("malformed HTTP response header line"))
            })?;
            let k = raw_k.trim().to_ascii_lowercase();
            let v = raw_v.trim();
            if k.is_empty() {
                return Err(ObjectStoreError::CorruptData(String::from(
                    "empty HTTP response header name",
                )));
            }
            if k == "content-length" {
                let parsed_cl = v.parse::<usize>().map_err(|_| {
                    ObjectStoreError::CorruptData(format!("invalid Content-Length `{v}`"))
                })?;
                if let Some(prev) = content_length
                    && prev != parsed_cl
                {
                    return Err(ObjectStoreError::CorruptData(String::from(
                        "conflicting duplicate Content-Length headers",
                    )));
                }
                content_length = Some(parsed_cl);
            } else if k == "transfer-encoding" {
                for coding in v.split(',').map(str::trim) {
                    if coding.eq_ignore_ascii_case("chunked") {
                        is_chunked = true;
                    }
                }
            }
            headers
                .entry(k)
                .and_modify(|existing| {
                    existing.push_str(", ");
                    existing.push_str(v);
                })
                .or_insert_with(|| v.to_owned());
        }

        buf.drain(..header_end);

        // RFC 9110 §15.2: skip 1xx interim responses (such as 100 Continue) except 101.
        if (100..200).contains(&status) && status != 101 {
            interim_seen += 1;
            if interim_seen > MAX_INTERIM_RESPONSES {
                return Err(ObjectStoreError::CorruptData(String::from(
                    "too many 1xx interim HTTP responses",
                )));
            }
            continue;
        }
        break (status, headers, content_length, is_chunked);
    };

    if req.method == HttpMethod::Head || status == 204 || status == 304 || status == 101 {
        return Ok(S3HttpResponse {
            status,
            headers,
            body: Vec::new(),
        });
    }

    let body = if is_chunked {
        let mut decoder = ChunkDecoder::new(req.max_response_bytes);
        loop {
            if decoder.advance(&mut buf)? {
                break decoder.out;
            }
            let n = stream.read(&mut tmp).await.map_err(ObjectStoreError::from)?;
            if n == 0 {
                return Err(ObjectStoreError::CorruptData(String::from(
                    "unexpected EOF inside chunked HTTP response",
                )));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
    } else if let Some(cl) = content_length {
        if cl > req.max_response_bytes {
            return Err(ObjectStoreError::CorruptData(format!(
                "response Content-Length {cl} exceeds max_response_bytes {}",
                req.max_response_bytes
            )));
        }
        while buf.len() < cl {
            let n = stream.read(&mut tmp).await.map_err(ObjectStoreError::from)?;
            if n == 0 {
                return Err(ObjectStoreError::Transient(String::from(
                    "unexpected EOF reading HTTP response body",
                )));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        buf.truncate(cl);
        buf
    } else {
        loop {
            if buf.len() > req.max_response_bytes {
                return Err(ObjectStoreError::CorruptData(format!(
                    "response body exceeded max_response_bytes {}",
                    req.max_response_bytes
                )));
            }
            let n = stream.read(&mut tmp).await.map_err(ObjectStoreError::from)?;
            if n == 0 {
                break buf;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
    };

    Ok(S3HttpResponse {
        status,
        headers,
        body,
    })
}

async fn send_once(
    client: &TokioS3HttpClient,
    req: S3HttpRequest,
) -> Result<S3HttpResponse, ObjectStoreError> {
    let parsed = parse_http_url(&req.url)?;
    let mut tcp = TcpStream::connect((parsed.host.as_str(), parsed.port))
        .await
        .map_err(ObjectStoreError::from)?;
    let _ = tcp.set_nodelay(true);

    if parsed.is_https {
        #[cfg(feature = "tls")]
        {
            let connector = match &client.tls_connector {
                Some(c) => c.clone(),
                None => default_webpki_tls_connector()?,
            };
            let server_name =
                rustls_pki_types::ServerName::try_from(parsed.host.clone()).map_err(|_| {
                    ObjectStoreError::InvalidConfig(format!(
                        "invalid TLS server name `{}`",
                        parsed.host
                    ))
                })?;
            let mut tls = connector
                .connect(server_name, tcp)
                .await
                .map_err(|e| ObjectStoreError::Io(format!("TLS handshake failed: {e}")))?;
            send_on_stream(&mut tls, &parsed, req).await
        }
        #[cfg(not(feature = "tls"))]
        {
            let _ = client;
            Err(ObjectStoreError::InvalidConfig(String::from(
                "https:// endpoints require the `tls` feature on `s3-tokio`",
            )))
        }
    } else {
        send_on_stream(&mut tcp, &parsed, req).await
    }
}

impl S3HttpClient for TokioS3HttpClient {
    async fn send(&self, req: S3HttpRequest) -> Result<S3HttpResponse, ObjectStoreError> {
        let timeout = req.timeout;
        match time::timeout(timeout, send_once(self, req)).await {
            Ok(res) => res,
            Err(_) => Err(ObjectStoreError::Transient(String::from(
                "Tokio S3 HTTP request timed out",
            ))),
        }
    }
}

#[cfg(feature = "cloud-auth")]
impl AuthHttpClient for TokioS3HttpClient {
    async fn send(&self, req: AuthHttpRequest) -> Result<AuthHttpResponse, String> {
        let method = match req.method {
            cloud_auth_core::HttpMethod::Get => HttpMethod::Get,
            cloud_auth_core::HttpMethod::Post => HttpMethod::Post,
            cloud_auth_core::HttpMethod::Put => HttpMethod::Put,
        };
        let resp = <Self as S3HttpClient>::send(
            self,
            S3HttpRequest {
                method,
                url: req.url.clone(),
                headers: req.headers.clone(),
                body: req.body.clone().unwrap_or_default(),
                timeout: req.timeout,
                max_response_bytes: req.max_response_bytes,
            },
        )
        .await
        .map_err(|e| e.to_string())?;
        Ok(AuthHttpResponse {
            status: resp.status,
            body: resp.body,
        })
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

    #[tokio::test]
    async fn handles_100_continue_duplicate_headers_and_streaming_chunked_without_eof() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf).await.unwrap();
            // Send 100 Continue followed by chunked 200 OK with duplicate headers,
            // intentionally keeping the TCP connection OPEN after 0\r\n\r\n!
            let payload = concat!(
                "HTTP/1.1 100 Continue\r\n\r\n",
                "HTTP/1.1 200 OK\r\n",
                "X-Custom: a\r\n",
                "x-custom: b\r\n",
                "Transfer-Encoding: chunked\r\n\r\n",
                "5\r\nhello\r\n",
                "6\r\n world\r\n",
                "0\r\n\r\n"
            );
            sock.write_all(payload.as_bytes()).await.unwrap();
            sock.flush().await.unwrap();
            // Keep socket alive longer than client timeout to prove chunked decoding
            // finishes immediately without waiting for TCP EOF!
            time::sleep(Duration::from_secs(5)).await;
        });

        let client = TokioS3HttpClient::new();
        let resp = <TokioS3HttpClient as S3HttpClient>::send(
            &client,
            S3HttpRequest {
                method: HttpMethod::Get,
                url: format!("http://127.0.0.1:{}/chunked", addr.port()),
                headers: Vec::new(),
                body: Vec::new(),
                timeout: Duration::from_secs(1),
                max_response_bytes: 1024,
            },
        )
        .await
        .unwrap();

        assert_eq!(resp.status, 200);
        assert_eq!(resp.headers.get("x-custom").map(String::as_str), Some("a, b"));
        assert_eq!(resp.body, b"hello world");

        // Verify CRLF injection is rejected before hitting the network.
        let bad = <TokioS3HttpClient as S3HttpClient>::send(
            &client,
            S3HttpRequest {
                method: HttpMethod::Get,
                url: format!("http://127.0.0.1:{}/bad", addr.port()),
                headers: vec![(String::from("x-bad"), String::from("ok\r\nEvil: 1"))],
                body: Vec::new(),
                timeout: Duration::from_secs(1),
                max_response_bytes: 1024,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(bad, ObjectStoreError::InvalidConfig(_)));

        server.abort();
    }

    #[cfg(feature = "tls")]
    #[tokio::test]
    async fn https_tls13_loopback_roundtrip() {
        let cert = rcgen::generate_simple_self_signed(vec![String::from("localhost")]).unwrap();
        let cert_der = rustls_pki_types::CertificateDer::from(cert.cert.der().to_vec());
        let key_der = rustls_pki_types::PrivateKeyDer::Pkcs8(
            rustls_pki_types::PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der()),
        );

        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let server_cfg = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert_der.clone()], key_der)
            .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_cfg));

        let mut roots = rustls::RootCertStore::empty();
        roots.add(cert_der).unwrap();
        let client_cfg = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut tls = acceptor.accept(tcp).await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = tls.read(&mut buf).await.unwrap();
            tls.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\ntls-ok")
                .await
                .unwrap();
            tls.flush().await.unwrap();
        });

        let client = TokioS3HttpClient::with_tls_config(Arc::new(client_cfg));
        let resp = <TokioS3HttpClient as S3HttpClient>::send(
            &client,
            S3HttpRequest {
                method: HttpMethod::Get,
                url: format!("https://localhost:{}/ping", addr.port()),
                headers: Vec::new(),
                body: Vec::new(),
                timeout: Duration::from_secs(2),
                max_response_bytes: 1024,
            },
        )
        .await
        .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, b"tls-ok");

        server.abort();
    }

    #[cfg(feature = "cloud-auth")]
    #[tokio::test]
    async fn cloud_auth_s3_tokio_static_credentials_bridge() {
        let http = TokioS3HttpClient::new();
        let aws_cfg = AwsAuthConfig::new(AwsCredentialsBackend::Static(
            AwsCredentials::new(
                "AKIAIOSFODNN7EXAMPLE",
                "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            )
            .with_session_token("session-token-demo"),
        ));
        let aws = AwsCredentialsClient::connect_with_clock(aws_cfg, http.clone(), TokioS3Clock)
            .await
            .unwrap();
        let s3_cfg = S3CoreConfig::new("http://127.0.0.1:9", "demo-bucket", "", "")
            .with_region("eu-north-1");
        let _client = s3_client_tokio_with_aws_auth(s3_cfg, http, aws).unwrap();
    }
}
