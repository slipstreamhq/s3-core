//! Runtime-agnostic S3 SigV4 request/presign builder and `!Send`-friendly async
//! [`S3Client`] driver supporting conditional PUTs, `Range` GETs, `ListObjectsV2`,
//! `CreateBucket`, multipart uploads, batch `DeleteObjects`, bounded transient retries,
//! and reactive `ExpiredToken` credential refresh.

use alloc::{
    borrow::ToOwned,
    boxed::Box,
    collections::BTreeMap,
    format,
    string::{String, ToString},
    sync::Arc,
    vec,
    vec::Vec,
};
use core::{fmt, future::Future, time::Duration};

#[cfg(feature = "std")]
use cloud_auth_sigv4::utc_sigv4_timestamps;
use cloud_auth_sigv4::{
    SigV4Credentials, SigV4Params, SigV4Request, canonicalize_header_value, sign_headers,
    sign_query, unix_secs_to_amz_date, uri_encode_component, uri_encode_path,
};
use zeroize::Zeroize as _;

use crate::{
    error::ObjectStoreError,
    store::{
        BoxStoreFuture, ByteRange, GetObjectOutput, ObjectMeta, ObjectStore, PutCondition,
        normalize_etag, quote_etag,
    },
    validate_object_key,
    xml::{
        BatchDeleteResult, CompleteMultipartResult, CompletedPart, MAX_MULTIPART_PART_NUMBER,
        MIN_MULTIPART_PART_NUMBER, MultipartUploadState, build_complete_multipart_upload_xml,
        build_create_bucket_xml, build_delete_objects_xml, content_sha256_base64,
        detect_s3_200_error, is_expired_token_s3_error_code, is_transient_http_status,
        is_transient_s3_error_code, map_error_response, map_s3_error_xml,
        parse_complete_multipart_upload_xml, parse_delete_objects_xml,
        parse_initiate_multipart_upload_xml, parse_list_objects_v2_xml, parse_s3_error_xml,
    },
};

/// Maximum HTTP response header section size permitted (`64 KiB`).
pub const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;

/// Default maximum object payload size accepted by [`S3Client`] (`128 MiB`).
pub const DEFAULT_MAX_S3_OBJECT_BYTES: usize = 128 * 1024 * 1024;

/// Maximum presigned URL validity duration supported by AWS SigV4 (`7` days = `604_800` seconds).
pub const MAX_PRESIGN_EXPIRES_SECS: u64 = 7 * 24 * 60 * 60;

const MAX_LIST_PAGES: usize = 10_000;

/// Snapshot of AWS SigV4 credentials returned by a dynamic [`S3CredentialsProvider`].
///
/// Automatically zeroizes `access_key_id`, `secret_access_key`, and `session_token`
/// on drop and redacts secrets in [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct ResolvedS3Credentials {
    /// AWS SigV4 access key ID.
    pub access_key_id: String,
    /// AWS SigV4 secret access key.
    pub secret_access_key: String,
    /// Optional temporary STS session token (`x-amz-security-token`).
    pub session_token: Option<String>,
}

impl Drop for ResolvedS3Credentials {
    fn drop(&mut self) {
        self.access_key_id.zeroize();
        self.secret_access_key.zeroize();
        if let Some(tok) = self.session_token.as_mut() {
            tok.zeroize();
        }
    }
}

impl ResolvedS3Credentials {
    /// Creates static SigV4 credentials without a session token.
    #[must_use]
    pub fn new(access_key_id: impl Into<String>, secret_access_key: impl Into<String>) -> Self {
        Self {
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token: None,
        }
    }

    /// Attaches a temporary STS session token (`x-amz-security-token`).
    #[must_use]
    pub fn with_session_token(mut self, token: impl Into<String>) -> Self {
        self.session_token = Some(token.into());
        self
    }
}

impl fmt::Debug for ResolvedS3Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedS3Credentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"<redacted>")
            .field("has_session_token", &self.session_token.is_some())
            .finish()
    }
}

/// Lock-fast dynamic SigV4 credential resolver invoked before signing each S3 request.
pub type S3CredentialsProvider =
    Arc<dyn Fn() -> Result<ResolvedS3Credentials, String> + Send + Sync>;

/// Validated S3 endpoint scheme and RFC 9110 `Host` header authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedEndpoint {
    /// Normalized URI scheme (`"http"` or `"https"`).
    pub scheme: &'static str,
    /// Canonical `Host` header value (omitting default ports `80` / `443`).
    pub host_header: String,
}

impl ParsedEndpoint {
    /// Parses and strictly validates an `http://` or `https://` S3 endpoint URL.
    pub fn parse(raw: &str) -> Result<Self, ObjectStoreError> {
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.is_empty()
            || trimmed
                .bytes()
                .any(|b| b <= 0x20 || b == 0x7f || b == b'?' || b == b'#')
        {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid S3 endpoint `{raw}`: contains whitespace, control bytes, query, or fragment"
            )));
        }

        let (scheme, default_port, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
            ("https", 443u16, r)
        } else if let Some(r) = trimmed.strip_prefix("http://") {
            ("http", 80u16, r)
        } else {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid S3 endpoint `{raw}`: scheme must be http:// or https://"
            )));
        };

        if rest.is_empty() || rest.contains('@') || rest.contains('/') {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "invalid S3 endpoint `{raw}`: authority must not be empty or contain userinfo/path"
            )));
        }

        let (host, port_opt) = if rest.starts_with('[') {
            let close = rest.find(']').ok_or_else(|| {
                ObjectStoreError::InvalidConfig(format!(
                    "invalid S3 endpoint `{raw}`: unterminated IPv6 bracket"
                ))
            })?;
            let host = &rest[..=close];
            if host.len() <= 2 {
                return Err(ObjectStoreError::InvalidConfig(format!(
                    "invalid S3 endpoint `{raw}`: empty IPv6 host"
                )));
            }
            let after = &rest[close + 1..];
            if after.is_empty() {
                (host.to_ascii_lowercase(), None)
            } else if let Some(port_str) = after.strip_prefix(':') {
                let port = parse_valid_port(raw, port_str)?;
                (host.to_ascii_lowercase(), Some(port))
            } else {
                return Err(ObjectStoreError::InvalidConfig(format!(
                    "invalid S3 endpoint `{raw}`: unexpected trailing authority bytes"
                )));
            }
        } else if let Some(colon) = rest.rfind(':') {
            if rest[..colon].contains(':') {
                return Err(ObjectStoreError::InvalidConfig(format!(
                    "invalid S3 endpoint `{raw}`: unbracketed IPv6 literal"
                )));
            }
            let host = &rest[..colon];
            if host.is_empty() {
                return Err(ObjectStoreError::InvalidConfig(format!(
                    "invalid S3 endpoint `{raw}`: empty host"
                )));
            }
            let port = parse_valid_port(raw, &rest[colon + 1..])?;
            (host.to_ascii_lowercase(), Some(port))
        } else {
            (rest.to_ascii_lowercase(), None)
        };

        let host_header = match port_opt {
            Some(port) if port != default_port => format!("{host}:{port}"),
            _ => host,
        };

        Ok(Self {
            scheme,
            host_header,
        })
    }

    /// Returns `true` if this endpoint uses TLS (`https://`).
    #[inline]
    pub const fn is_https(&self) -> bool {
        matches!(self.scheme.as_bytes(), b"https")
    }
}

fn parse_valid_port(raw: &str, port_str: &str) -> Result<u16, ObjectStoreError> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "invalid S3 endpoint `{raw}`: malformed port `{port_str}`"
        )));
    }
    let port = port_str.parse::<u16>().map_err(|_| {
        ObjectStoreError::InvalidConfig(format!("invalid S3 endpoint `{raw}`: port out of range"))
    })?;
    if port == 0 {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "invalid S3 endpoint `{raw}`: port must be non-zero"
        )));
    }
    Ok(port)
}

/// Validates an S3 bucket name against empty or illegal URI/header characters.
pub fn validate_bucket_name(bucket: &str) -> Result<(), ObjectStoreError> {
    if bucket.is_empty()
        || bucket
            .bytes()
            .any(|b| b == b'/' || b == 0 || b == b'\r' || b == b'\n' || b == b' ')
    {
        return Err(ObjectStoreError::InvalidConfig(format!(
            "invalid S3 bucket name `{bucket}`"
        )));
    }
    Ok(())
}

/// Runtime-agnostic configuration for [`S3RequestSigner`] and [`S3Client`].
#[derive(Clone)]
pub struct S3CoreConfig {
    /// Endpoint URL, e.g. `"http://127.0.0.1:9000"` or `"https://s3.us-east-1.amazonaws.com"`.
    pub endpoint: String,
    /// Target S3 bucket name.
    pub bucket: String,
    /// AWS SigV4 region name (default `"us-east-1"`).
    pub region: String,
    /// AWS SigV4 access key ID (unused when a dynamic credentials provider is attached).
    pub access_key_id: String,
    /// AWS SigV4 secret access key (unused when a dynamic credentials provider is attached).
    pub secret_access_key: String,
    /// Optional temporary STS session token (`x-amz-security-token`).
    pub session_token: Option<String>,
    /// When `false` (default), uses path-style requests (`/<bucket>/<key>`).
    /// When `true`, uses virtual-hosted-style requests (`<bucket>.<host>/<key>`).
    pub virtual_host_style: bool,
    /// Per-attempt HTTP request/response timeout (default `30s`).
    pub request_timeout: Duration,
    /// Maximum retry attempts on transient 5xx / 429 / connection errors (default `3`).
    pub max_retries: usize,
    /// Base backoff duration between transient retries (default `50ms`, doubled each attempt).
    pub retry_base_backoff: Duration,
    /// Hard upper bound on downloaded object body bytes (default `128 MiB`).
    pub max_object_bytes: usize,
    credentials_provider: Option<S3CredentialsProvider>,
}

impl fmt::Debug for S3CoreConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3CoreConfig")
            .field("endpoint", &self.endpoint)
            .field("bucket", &self.bucket)
            .field("region", &self.region)
            .field("virtual_host_style", &self.virtual_host_style)
            .field("request_timeout", &self.request_timeout)
            .field("max_retries", &self.max_retries)
            .field("max_object_bytes", &self.max_object_bytes)
            .field(
                "has_credentials_provider",
                &self.credentials_provider.is_some(),
            )
            .finish()
    }
}

impl S3CoreConfig {
    /// Creates an [`S3CoreConfig`] targeting `endpoint` and `bucket` with static SigV4 credentials.
    pub fn new(
        endpoint: impl Into<String>,
        bucket: impl Into<String>,
        access_key_id: impl Into<String>,
        secret_access_key: impl Into<String>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            bucket: bucket.into(),
            region: String::from("us-east-1"),
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token: None,
            virtual_host_style: false,
            request_timeout: Duration::from_secs(30),
            max_retries: 3,
            retry_base_backoff: Duration::from_millis(50),
            max_object_bytes: DEFAULT_MAX_S3_OBJECT_BYTES,
            credentials_provider: None,
        }
    }

    /// Creates an [`S3CoreConfig`] backed by a dynamic [`S3CredentialsProvider`].
    #[must_use]
    pub fn with_provider(
        endpoint: impl Into<String>,
        bucket: impl Into<String>,
        provider: S3CredentialsProvider,
    ) -> Self {
        let mut cfg = Self::new(endpoint, bucket, "", "");
        cfg.credentials_provider = Some(provider);
        cfg
    }

    /// Attaches or replaces the dynamic [`S3CredentialsProvider`] on this configuration.
    #[must_use]
    pub fn with_credentials_provider(mut self, provider: S3CredentialsProvider) -> Self {
        self.credentials_provider = Some(provider);
        self
    }

    /// Sets the AWS SigV4 region name.
    #[must_use]
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = region.into();
        self
    }

    /// Sets an optional temporary session token (`x-amz-security-token`).
    #[must_use]
    pub fn with_session_token(mut self, token: impl Into<String>) -> Self {
        self.session_token = Some(token.into());
        self
    }

    /// Enables or disables virtual-hosted-style bucket addressing.
    #[must_use]
    pub const fn with_virtual_host_style(mut self, enabled: bool) -> Self {
        self.virtual_host_style = enabled;
        self
    }

    /// Overrides the per-attempt HTTP request timeout.
    #[must_use]
    pub const fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Overrides the maximum transient retry count.
    #[must_use]
    pub const fn with_max_retries(mut self, retries: usize) -> Self {
        self.max_retries = retries;
        self
    }

    /// Overrides the base retry backoff duration.
    #[must_use]
    pub const fn with_retry_base_backoff(mut self, backoff: Duration) -> Self {
        self.retry_base_backoff = backoff;
        self
    }

    /// Overrides the hard upper bound on downloaded object body bytes.
    #[must_use]
    pub const fn with_max_object_bytes(mut self, max_bytes: usize) -> Self {
        self.max_object_bytes = max_bytes;
        self
    }

    /// Returns `true` if a dynamic [`S3CredentialsProvider`] is attached.
    #[inline]
    pub fn has_credentials_provider(&self) -> bool {
        self.credentials_provider.is_some()
    }

    /// Validates bucket name, credentials presence, and endpoint URL.
    pub fn validate(&self) -> Result<ParsedEndpoint, ObjectStoreError> {
        validate_bucket_name(&self.bucket)?;
        if self.credentials_provider.is_none()
            && (self.access_key_id.is_empty() || self.secret_access_key.is_empty())
        {
            return Err(ObjectStoreError::InvalidConfig(String::from(
                "S3 credentials must be non-empty when no credentials provider is configured",
            )));
        }
        ParsedEndpoint::parse(&self.endpoint)
    }

    /// Resolves the current SigV4 credentials snapshot from the dynamic provider or static fields.
    pub fn resolve_credentials(&self) -> Result<ResolvedS3Credentials, ObjectStoreError> {
        if let Some(ref provider) = self.credentials_provider {
            let resolved = provider().map_err(|err| {
                ObjectStoreError::Transient(format!("S3 dynamic credentials unavailable: {err}"))
            })?;
            if resolved.access_key_id.is_empty() || resolved.secret_access_key.is_empty() {
                return Err(ObjectStoreError::InvalidConfig(String::from(
                    "S3 credentials provider returned empty access_key_id or secret_access_key",
                )));
            }
            return Ok(resolved);
        }
        Ok(ResolvedS3Credentials {
            access_key_id: self.access_key_id.clone(),
            secret_access_key: self.secret_access_key.clone(),
            session_token: self.session_token.clone(),
        })
    }
}

/// HTTP method used in S3 requests and presigned URLs.
///
/// Pure `#![no_std]` enum avoiding a hard dependency on the `std`-only `http`
/// crate. Enable the optional `http` (or default `std`) feature for lossless
/// conversions to and from `http::Method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HttpMethod {
    /// HTTP `GET`.
    Get,
    /// HTTP `PUT`.
    Put,
    /// HTTP `POST`.
    Post,
    /// HTTP `HEAD`.
    Head,
    /// HTTP `DELETE`.
    Delete,
}

impl HttpMethod {
    /// Uppercase alias for [`Self::Get`].
    pub const GET: Self = Self::Get;
    /// Uppercase alias for [`Self::Put`].
    pub const PUT: Self = Self::Put;
    /// Uppercase alias for [`Self::Post`].
    pub const POST: Self = Self::Post;
    /// Uppercase alias for [`Self::Head`].
    pub const HEAD: Self = Self::Head;
    /// Uppercase alias for [`Self::Delete`].
    pub const DELETE: Self = Self::Delete;

    /// Returns the uppercase RFC 9110 HTTP method token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Put => "PUT",
            Self::Post => "POST",
            Self::Head => "HEAD",
            Self::Delete => "DELETE",
        }
    }
}

impl fmt::Display for HttpMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(feature = "http")]
impl From<HttpMethod> for http::Method {
    #[inline]
    fn from(method: HttpMethod) -> Self {
        match method {
            HttpMethod::Get => Self::GET,
            HttpMethod::Put => Self::PUT,
            HttpMethod::Post => Self::POST,
            HttpMethod::Head => Self::HEAD,
            HttpMethod::Delete => Self::DELETE,
        }
    }
}

#[cfg(feature = "http")]
impl TryFrom<&http::Method> for HttpMethod {
    type Error = ObjectStoreError;

    fn try_from(method: &http::Method) -> Result<Self, Self::Error> {
        match *method {
            http::Method::GET => Ok(Self::Get),
            http::Method::PUT => Ok(Self::Put),
            http::Method::POST => Ok(Self::Post),
            http::Method::HEAD => Ok(Self::Head),
            http::Method::DELETE => Ok(Self::Delete),
            _ => Err(ObjectStoreError::InvalidConfig(format!(
                "unsupported S3 HTTP method `{method}`"
            ))),
        }
    }
}

#[cfg(feature = "http")]
impl TryFrom<http::Method> for HttpMethod {
    type Error = ObjectStoreError;

    fn try_from(method: http::Method) -> Result<Self, Self::Error> {
        Self::try_from(&method)
    }
}

/// Outbound SigV4-signed HTTP request handed to [`S3HttpClient::send`].
///
/// Redacts header values in [`fmt::Debug`] so SigV4 signatures and temporary
/// STS session tokens are never leaked to logs.
#[derive(Clone, PartialEq, Eq)]
pub struct S3HttpRequest {
    /// HTTP method (`GET`, `PUT`, `POST`, `HEAD`, `DELETE`).
    pub method: HttpMethod,
    /// Fully encoded target URL preserving S3 dot segments verbatim.
    pub url: String,
    /// Signed HTTP headers `(lowercase_name, value)`.
    pub headers: Vec<(String, String)>,
    /// Request body bytes (empty for `GET`/`HEAD`/`DELETE`).
    pub body: Vec<u8>,
    /// Per-attempt timeout.
    pub timeout: Duration,
    /// Hard maximum accepted response body bytes.
    pub max_response_bytes: usize,
}

impl fmt::Debug for S3HttpRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3HttpRequest")
            .field("method", &self.method)
            .field("url", &self.url)
            .field(
                "header_names",
                &self
                    .headers
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("body_len", &self.body.len())
            .field("timeout", &self.timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .finish()
    }
}

/// Raw HTTP response returned by [`S3HttpClient::send`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3HttpResponse {
    /// HTTP status code (e.g., `200`, `204`, `206`, `404`, `412`, `503`).
    pub status: u16,
    /// Lowercase response header map.
    pub headers: BTreeMap<String, String>,
    /// Response body bytes (empty for `HEAD`, `204`, `304`).
    pub body: Vec<u8>,
}

/// Presigned S3 URL produced by [`S3RequestSigner::presign_url_at`] / [`S3Client::presign_url`].
#[derive(Clone, PartialEq, Eq)]
pub struct PresignedUrl {
    /// HTTP method authorized by this presigned URL.
    pub method: HttpMethod,
    /// Complete SigV4 query-authenticated URL.
    pub url: String,
    /// Validity duration from the signing timestamp.
    pub expires_in: Duration,
    /// Signed headers that the caller must include when issuing the request (excluding `host`).
    pub signed_headers: Vec<(String, String)>,
}

impl fmt::Debug for PresignedUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PresignedUrl")
            .field("method", &self.method)
            .field("expires_in", &self.expires_in)
            .field("url_len", &self.url.len())
            .field(
                "signed_header_names",
                &self
                    .signed_headers
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// Minimal `!Send`-friendly async HTTP transport trait for [`S3Client`].
///
/// Implementations MUST disable automatic HTTP redirects and enforce `req.timeout`
/// and `req.max_response_bytes` (returning an empty body for `HEAD`, `204`, `304`).
pub trait S3HttpClient: fmt::Debug + 'static {
    /// Sends `req` and returns the raw HTTP response.
    fn send(
        &self,
        req: S3HttpRequest,
    ) -> impl Future<Output = Result<S3HttpResponse, ObjectStoreError>>;
}

/// Minimal `!Send`-friendly async sleep and UTC wall-clock seam used for
/// SigV4 request signing and exponential retry backoff.
pub trait S3Clock: fmt::Debug + 'static {
    /// Suspends for `duration`.
    fn sleep(&self, duration: Duration) -> impl Future<Output = ()>;

    /// Returns the current UTC wall-clock time as seconds since `1970-01-01T00:00:00Z`.
    ///
    /// Under the default `std` feature, defaults to [`std::time::SystemTime::now`].
    /// Under `#![no_std]`, callers must provide a calibrated UTC clock for SigV4 signing.
    #[cfg(feature = "std")]
    fn unix_now_secs(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    /// Returns the current UTC wall-clock time as seconds since `1970-01-01T00:00:00Z`.
    #[cfg(not(feature = "std"))]
    fn unix_now_secs(&self) -> u64;
}

/// Optional reactive credential refresh hook invoked once per operation when S3 responds
/// with `ExpiredToken`, `ExpiredTokenException`, or `InvalidToken`.
pub trait S3TokenRefresher: fmt::Debug + 'static {
    /// Attempts to refresh credentials; returns `true` if refreshed and the request should retry.
    fn refresh_expired_token(&self) -> impl Future<Output = bool>;
}

/// Default no-op [`S3TokenRefresher`] for static credentials or non-refreshable providers.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopTokenRefresher;

impl S3TokenRefresher for NoopTokenRefresher {
    async fn refresh_expired_token(&self) -> bool {
        false
    }
}

/// Pure sans-IO AWS SigV4 S3 request and presigned-URL builder.
#[derive(Clone, Debug)]
pub struct S3RequestSigner {
    config: S3CoreConfig,
    endpoint: ParsedEndpoint,
}

impl S3RequestSigner {
    /// Validates `config` and constructs a new [`S3RequestSigner`].
    pub fn new(config: S3CoreConfig) -> Result<Self, ObjectStoreError> {
        let endpoint = config.validate()?;
        Ok(Self { config, endpoint })
    }

    /// Borrows the underlying [`S3CoreConfig`].
    #[inline]
    pub const fn config(&self) -> &S3CoreConfig {
        &self.config
    }

    /// Borrows the validated [`ParsedEndpoint`].
    #[inline]
    pub const fn endpoint(&self) -> &ParsedEndpoint {
        &self.endpoint
    }

    fn resolve_host_and_uri(&self, key: Option<&str>) -> (String, String) {
        if self.config.virtual_host_style {
            let host = format!("{}.{}", self.config.bucket, self.endpoint.host_header);
            let uri = match key {
                Some(k) => format!("/{}", uri_encode_path(k)),
                None => String::from("/"),
            };
            (host, uri)
        } else {
            let host = self.endpoint.host_header.clone();
            let uri = match key {
                Some(k) => format!(
                    "/{}/{}",
                    uri_encode_component(&self.config.bucket),
                    uri_encode_path(k)
                ),
                None => format!("/{}", uri_encode_component(&self.config.bucket)),
            };
            (host, uri)
        }
    }

    /// Builds a SigV4-signed [`S3HttpRequest`] using the current UTC wall clock.
    #[cfg(feature = "std")]
    pub fn build_signed_request(
        &self,
        method: HttpMethod,
        key: Option<&str>,
        query: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<S3HttpRequest, ObjectStoreError> {
        let (_, amz_date) = utc_sigv4_timestamps();
        self.build_signed_request_at(method, key, query, extra_headers, body, &amz_date)
    }

    /// Builds a SigV4-signed [`S3HttpRequest`] at the given UTC Unix timestamp in seconds.
    pub fn build_signed_request_at_unix(
        &self,
        method: HttpMethod,
        key: Option<&str>,
        query: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
        unix_secs: u64,
    ) -> Result<S3HttpRequest, ObjectStoreError> {
        let (_, amz_date) = unix_secs_to_amz_date(unix_secs);
        self.build_signed_request_at(method, key, query, extra_headers, body, &amz_date)
    }

    /// Builds a SigV4-signed [`S3HttpRequest`] using an explicit `amz_date` (`YYYYMMDDTHHMMSSZ`),
    /// ideal for deterministic protocol verification.
    pub fn build_signed_request_at(
        &self,
        method: HttpMethod,
        key: Option<&str>,
        query: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
        amz_date: &str,
    ) -> Result<S3HttpRequest, ObjectStoreError> {
        let (host_hdr, encoded_uri) = self.resolve_host_and_uri(key);
        let query_owned: Vec<(String, String)> = query
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();

        let mut req_headers: Vec<(String, String)> = Vec::with_capacity(extra_headers.len() + 5);
        req_headers.push((String::from("host"), host_hdr.clone()));
        for &(k, v) in extra_headers {
            req_headers.push((k.to_ascii_lowercase(), canonicalize_header_value(v)));
        }

        let resolved = self.config.resolve_credentials()?;
        let creds = SigV4Credentials {
            access_key_id: &resolved.access_key_id,
            secret_access_key: &resolved.secret_access_key,
            session_token: resolved.session_token.as_deref(),
        };
        let params = SigV4Params {
            region: &self.config.region,
            service: "s3",
            amz_date,
            normalize_uri_path: false,
            include_payload_hash_header: true,
            omit_session_token_from_signature: false,
        };
        let sig_input = SigV4Request {
            method: method.as_str(),
            path: &encoded_uri,
            encode_path: false,
            query: query_owned,
            headers: req_headers.clone(),
            body,
            payload_hash_override: None,
        };
        let signed = sign_headers(&creds, &params, &sig_input);

        let full_url = if signed.canonical_query.is_empty() {
            format!(
                "{}://{host_hdr}{}",
                self.endpoint.scheme, signed.canonical_uri
            )
        } else {
            format!(
                "{}://{host_hdr}{}?{}",
                self.endpoint.scheme, signed.canonical_uri, signed.canonical_query
            )
        };

        req_headers.push((String::from("x-amz-content-sha256"), signed.payload_hash));
        req_headers.push((String::from("x-amz-date"), amz_date.to_owned()));
        if let Some(ref token) = resolved.session_token {
            req_headers.push((
                String::from("x-amz-security-token"),
                canonicalize_header_value(token),
            ));
        }
        req_headers.push((String::from("authorization"), signed.authorization_header));

        Ok(S3HttpRequest {
            method,
            url: full_url,
            headers: req_headers,
            body: body.to_vec(),
            timeout: self.config.request_timeout,
            max_response_bytes: self.config.max_object_bytes,
        })
    }

    /// Generates a SigV4 query-authenticated presigned URL valid for `expires_secs` (`1..=604_800`).
    #[cfg(feature = "std")]
    pub fn presign_url(
        &self,
        method: HttpMethod,
        key: &str,
        expires_secs: u64,
        extra_headers: &[(&str, &str)],
    ) -> Result<PresignedUrl, ObjectStoreError> {
        let (_, amz_date) = utc_sigv4_timestamps();
        self.presign_url_at(method, key, expires_secs, extra_headers, &amz_date)
    }

    /// Generates a SigV4 query-authenticated presigned URL at the given UTC Unix timestamp.
    pub fn presign_url_at_unix(
        &self,
        method: HttpMethod,
        key: &str,
        expires_secs: u64,
        extra_headers: &[(&str, &str)],
        unix_secs: u64,
    ) -> Result<PresignedUrl, ObjectStoreError> {
        let (_, amz_date) = unix_secs_to_amz_date(unix_secs);
        self.presign_url_at(method, key, expires_secs, extra_headers, &amz_date)
    }

    /// Generates a deterministic SigV4 query-authenticated presigned URL at explicit `amz_date`.
    pub fn presign_url_at(
        &self,
        method: HttpMethod,
        key: &str,
        expires_secs: u64,
        extra_headers: &[(&str, &str)],
        amz_date: &str,
    ) -> Result<PresignedUrl, ObjectStoreError> {
        validate_object_key(key)?;
        if expires_secs == 0 || expires_secs > MAX_PRESIGN_EXPIRES_SECS {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "presigned URL expires_secs must be in 1..={MAX_PRESIGN_EXPIRES_SECS}, got {expires_secs}"
            )));
        }

        let (host_hdr, encoded_uri) = self.resolve_host_and_uri(Some(key));
        let mut sig_headers: Vec<(String, String)> = Vec::with_capacity(extra_headers.len() + 1);
        sig_headers.push((String::from("host"), host_hdr.clone()));
        let mut caller_headers = Vec::with_capacity(extra_headers.len());
        for &(k, v) in extra_headers {
            let name = k.to_ascii_lowercase();
            let val = canonicalize_header_value(v);
            sig_headers.push((name.clone(), val.clone()));
            if name != "host" {
                caller_headers.push((name, val));
            }
        }

        let resolved = self.config.resolve_credentials()?;
        let creds = SigV4Credentials {
            access_key_id: &resolved.access_key_id,
            secret_access_key: &resolved.secret_access_key,
            session_token: resolved.session_token.as_deref(),
        };
        let params = SigV4Params {
            region: &self.config.region,
            service: "s3",
            amz_date,
            normalize_uri_path: false,
            include_payload_hash_header: false,
            omit_session_token_from_signature: false,
        };
        let sig_input = SigV4Request {
            method: method.as_str(),
            path: &encoded_uri,
            encode_path: false,
            query: Vec::new(),
            headers: sig_headers,
            body: &[],
            payload_hash_override: Some("UNSIGNED-PAYLOAD"),
        };
        let signed = sign_query(&creds, &params, &sig_input, expires_secs);
        let url = format!(
            "{}://{host_hdr}{}?{}",
            self.endpoint.scheme, signed.canonical_uri, signed.signed_query
        );
        Ok(PresignedUrl {
            method,
            url,
            expires_in: Duration::from_secs(expires_secs),
            signed_headers: caller_headers,
        })
    }

    /// Convenience helper generating a presigned `GET` download URL.
    #[cfg(feature = "std")]
    pub fn presign_get(
        &self,
        key: &str,
        expires_secs: u64,
    ) -> Result<PresignedUrl, ObjectStoreError> {
        self.presign_url(HttpMethod::GET, key, expires_secs, &[])
    }

    /// Convenience helper generating a presigned `PUT` upload URL.
    #[cfg(feature = "std")]
    pub fn presign_put(
        &self,
        key: &str,
        expires_secs: u64,
        extra_headers: &[(&str, &str)],
    ) -> Result<PresignedUrl, ObjectStoreError> {
        self.presign_url(HttpMethod::PUT, key, expires_secs, extra_headers)
    }

    /// Convenience helper generating a presigned `HEAD` URL.
    #[cfg(feature = "std")]
    pub fn presign_head(
        &self,
        key: &str,
        expires_secs: u64,
    ) -> Result<PresignedUrl, ObjectStoreError> {
        self.presign_url(HttpMethod::HEAD, key, expires_secs, &[])
    }

    /// Convenience helper generating a presigned `DELETE` URL.
    #[cfg(feature = "std")]
    pub fn presign_delete(
        &self,
        key: &str,
        expires_secs: u64,
    ) -> Result<PresignedUrl, ObjectStoreError> {
        self.presign_url(HttpMethod::DELETE, key, expires_secs, &[])
    }
}

/// Runtime-agnostic S3-compatible [`ObjectStore`] client parameterized over any
/// [`S3HttpClient`], [`S3Clock`], and optional [`S3TokenRefresher`].
#[derive(Clone, Debug)]
pub struct S3Client<H, C, R = NoopTokenRefresher> {
    signer: S3RequestSigner,
    http: H,
    clock: C,
    refresher: R,
}

impl<H: S3HttpClient, C: S3Clock> S3Client<H, C, NoopTokenRefresher> {
    /// Creates a new [`S3Client`] without reactive token refresh.
    pub fn new(config: S3CoreConfig, http: H, clock: C) -> Result<Self, ObjectStoreError> {
        Self::with_refresher(config, http, clock, NoopTokenRefresher)
    }
}

impl<H: S3HttpClient, C: S3Clock, R: S3TokenRefresher> S3Client<H, C, R> {
    /// Creates a new [`S3Client`] with a custom [`S3TokenRefresher`].
    pub fn with_refresher(
        config: S3CoreConfig,
        http: H,
        clock: C,
        refresher: R,
    ) -> Result<Self, ObjectStoreError> {
        let signer = S3RequestSigner::new(config)?;
        Ok(Self {
            signer,
            http,
            clock,
            refresher,
        })
    }

    /// Returns the configured S3 bucket name.
    #[inline]
    pub fn bucket(&self) -> &str {
        &self.signer.config.bucket
    }

    /// Borrows the underlying [`S3CoreConfig`].
    #[inline]
    pub const fn config(&self) -> &S3CoreConfig {
        self.signer.config()
    }

    /// Borrows the underlying [`S3RequestSigner`].
    #[inline]
    pub const fn signer(&self) -> &S3RequestSigner {
        &self.signer
    }

    /// Borrows the underlying [`S3HttpClient`].
    #[inline]
    pub const fn http_client(&self) -> &H {
        &self.http
    }

    /// Borrows the underlying [`S3Clock`].
    #[inline]
    pub const fn clock(&self) -> &C {
        &self.clock
    }

    /// Borrows the underlying [`S3TokenRefresher`].
    #[inline]
    pub const fn refresher(&self) -> &R {
        &self.refresher
    }

    /// Builds a SigV4-signed [`S3HttpRequest`] using this client's [`S3Clock`].
    pub fn build_signed_request(
        &self,
        method: HttpMethod,
        key: Option<&str>,
        query: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<S3HttpRequest, ObjectStoreError> {
        self.signer.build_signed_request_at_unix(
            method,
            key,
            query,
            extra_headers,
            body,
            self.clock.unix_now_secs(),
        )
    }

    /// Builds a deterministic SigV4-signed [`S3HttpRequest`] at explicit `amz_date`.
    pub fn build_signed_request_at(
        &self,
        method: HttpMethod,
        key: Option<&str>,
        query: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
        amz_date: &str,
    ) -> Result<S3HttpRequest, ObjectStoreError> {
        self.signer
            .build_signed_request_at(method, key, query, extra_headers, body, amz_date)
    }

    /// Generates a SigV4 presigned URL for `method` and `key` using this client's [`S3Clock`].
    pub fn presign_url(
        &self,
        method: HttpMethod,
        key: &str,
        expires_secs: u64,
        extra_headers: &[(&str, &str)],
    ) -> Result<PresignedUrl, ObjectStoreError> {
        self.signer.presign_url_at_unix(
            method,
            key,
            expires_secs,
            extra_headers,
            self.clock.unix_now_secs(),
        )
    }

    /// Generates a deterministic SigV4 presigned URL at explicit `amz_date`.
    pub fn presign_url_at(
        &self,
        method: HttpMethod,
        key: &str,
        expires_secs: u64,
        extra_headers: &[(&str, &str)],
        amz_date: &str,
    ) -> Result<PresignedUrl, ObjectStoreError> {
        self.signer
            .presign_url_at(method, key, expires_secs, extra_headers, amz_date)
    }

    /// Ensures the configured bucket exists (`PUT /<bucket>`), sending
    /// `<CreateBucketConfiguration>` when `region != "us-east-1"` and treating `200`, `201`,
    /// `204`, and `409` (`BucketAlreadyOwnedByYou` / `BucketAlreadyExists`) as success.
    pub async fn ensure_bucket(&self) -> Result<(), ObjectStoreError> {
        let (body, extra_headers): (Vec<u8>, Vec<(&str, &str)>) =
            if self.signer.config.region == "us-east-1" {
                (Vec::new(), Vec::new())
            } else {
                let xml = build_create_bucket_xml(&self.signer.config.region);
                (xml.into_bytes(), vec![("content-type", "application/xml")])
            };

        let resp = self
            .execute_with_retries(HttpMethod::PUT, None, &[], &extra_headers, &body, true)
            .await?;
        match resp.status {
            200 | 201 | 204 => {
                if let Some(err_xml) = detect_s3_200_error(&resp.body) {
                    return Err(map_s3_error_xml(
                        resp.status,
                        &self.signer.config.bucket,
                        &err_xml,
                    ));
                }
                Ok(())
            }
            409 => {
                if let Some(err_xml) = parse_s3_error_xml(&resp.body) {
                    if matches!(
                        err_xml.code.as_str(),
                        "BucketAlreadyOwnedByYou" | "BucketAlreadyExists"
                    ) {
                        Ok(())
                    } else {
                        Err(map_s3_error_xml(409, &self.signer.config.bucket, &err_xml))
                    }
                } else {
                    Ok(())
                }
            }
            code => Err(map_error_response(
                code,
                &self.signer.config.bucket,
                &resp.body,
            )),
        }
    }

    /// Initiates an S3 multipart upload (`POST /<key>?uploads`), returning a fresh
    /// [`MultipartUploadState`] seeded with the server-assigned `UploadId`.
    pub async fn create_multipart_upload(
        &self,
        key: &str,
        extra_headers: &[(&str, &str)],
    ) -> Result<MultipartUploadState, ObjectStoreError> {
        validate_object_key(key)?;
        let resp = self
            .execute_with_retries(
                HttpMethod::POST,
                Some(key),
                &[("uploads", "")],
                extra_headers,
                &[],
                true,
            )
            .await?;
        if resp.status != 200 {
            return Err(map_error_response(resp.status, key, &resp.body));
        }
        if let Some(err_xml) = detect_s3_200_error(&resp.body) {
            return Err(map_s3_error_xml(resp.status, key, &err_xml));
        }
        let xml = core::str::from_utf8(&resp.body).map_err(|_| {
            ObjectStoreError::CorruptData(String::from(
                "CreateMultipartUpload XML response is not valid UTF-8",
            ))
        })?;
        let upload_id = parse_initiate_multipart_upload_xml(xml)?;
        MultipartUploadState::new(key, upload_id)
    }

    /// Uploads one part (`1..=10_000`) for an active [`MultipartUploadState`]
    /// (`PUT /<key>?partNumber=<n>&uploadId=<id>`) and records its ETag in `state`.
    pub async fn upload_part(
        &self,
        state: &mut MultipartUploadState,
        part_number: u32,
        bytes: Vec<u8>,
    ) -> Result<CompletedPart, ObjectStoreError> {
        if state.is_finalized() {
            return Err(ObjectStoreError::InvalidConfig(String::from(
                "cannot upload part to finalized multipart upload",
            )));
        }
        if !(MIN_MULTIPART_PART_NUMBER..=MAX_MULTIPART_PART_NUMBER).contains(&part_number) {
            return Err(ObjectStoreError::InvalidConfig(format!(
                "multipart part number {part_number} outside {MIN_MULTIPART_PART_NUMBER}..={MAX_MULTIPART_PART_NUMBER}"
            )));
        }
        let part_num_str = part_number.to_string();
        let query = [
            ("partNumber", part_num_str.as_str()),
            ("uploadId", state.upload_id()),
        ];
        let resp = self
            .execute_with_retries(
                HttpMethod::PUT,
                Some(state.key()),
                &query,
                &[],
                &bytes,
                true,
            )
            .await?;
        match resp.status {
            200 | 201 | 204 => {
                if let Some(err_xml) = detect_s3_200_error(&resp.body) {
                    return Err(map_s3_error_xml(resp.status, state.key(), &err_xml));
                }
                let etag = resp
                    .headers
                    .get("etag")
                    .map(|s| normalize_etag(s))
                    .unwrap_or_default();
                state.record_part(part_number, &etag)?;
                Ok(CompletedPart { part_number, etag })
            }
            code => Err(map_error_response(code, state.key(), &resp.body)),
        }
    }

    /// Completes an active [`MultipartUploadState`] (`POST /<key>?uploadId=<id>`),
    /// handling S3 HTTP-200 embedded `<Error>` payloads cleanly.
    pub async fn complete_multipart_upload(
        &self,
        state: &mut MultipartUploadState,
    ) -> Result<CompleteMultipartResult, ObjectStoreError> {
        let xml_body = state.build_complete_xml()?;
        let query = [("uploadId", state.upload_id())];
        let resp = self
            .execute_with_retries(
                HttpMethod::POST,
                Some(state.key()),
                &query,
                &[("content-type", "application/xml")],
                xml_body.as_bytes(),
                true,
            )
            .await?;
        if resp.status != 200 {
            return Err(map_error_response(resp.status, state.key(), &resp.body));
        }
        if let Some(err_xml) = detect_s3_200_error(&resp.body) {
            return Err(map_s3_error_xml(resp.status, state.key(), &err_xml));
        }
        let xml = core::str::from_utf8(&resp.body).map_err(|_| {
            ObjectStoreError::CorruptData(String::from(
                "CompleteMultipartUpload XML response is not valid UTF-8",
            ))
        })?;
        let result = parse_complete_multipart_upload_xml(xml)?;
        state.mark_finalized();
        Ok(result)
    }

    /// Completes a multipart upload from explicit `(key, upload_id, parts)` without holding a
    /// [`MultipartUploadState`].
    pub async fn complete_multipart_upload_parts(
        &self,
        key: &str,
        upload_id: &str,
        parts: &[CompletedPart],
    ) -> Result<CompleteMultipartResult, ObjectStoreError> {
        validate_object_key(key)?;
        let xml_body = build_complete_multipart_upload_xml(parts)?;
        let query = [("uploadId", upload_id)];
        let resp = self
            .execute_with_retries(
                HttpMethod::POST,
                Some(key),
                &query,
                &[("content-type", "application/xml")],
                xml_body.as_bytes(),
                true,
            )
            .await?;
        if resp.status != 200 {
            return Err(map_error_response(resp.status, key, &resp.body));
        }
        if let Some(err_xml) = detect_s3_200_error(&resp.body) {
            return Err(map_s3_error_xml(resp.status, key, &err_xml));
        }
        let xml = core::str::from_utf8(&resp.body).map_err(|_| {
            ObjectStoreError::CorruptData(String::from(
                "CompleteMultipartUpload XML response is not valid UTF-8",
            ))
        })?;
        parse_complete_multipart_upload_xml(xml)
    }

    /// Aborts an in-flight multipart upload (`DELETE /<key>?uploadId=<id>`).
    ///
    /// Idempotent on HTTP `404` / `NoSuchUpload`.
    pub async fn abort_multipart_upload(
        &self,
        state: &mut MultipartUploadState,
    ) -> Result<(), ObjectStoreError> {
        let query = [("uploadId", state.upload_id())];
        let resp = self
            .execute_with_retries(
                HttpMethod::DELETE,
                Some(state.key()),
                &query,
                &[],
                &[],
                true,
            )
            .await?;
        match resp.status {
            200 | 202 | 204 | 404 => {
                if resp.status != 404
                    && let Some(err_xml) = detect_s3_200_error(&resp.body)
                {
                    return Err(map_s3_error_xml(resp.status, state.key(), &err_xml));
                }
                state.mark_finalized();
                Ok(())
            }
            code => Err(map_error_response(code, state.key(), &resp.body)),
        }
    }

    /// Batch-deletes up to `1_000` object keys in a single S3 `DeleteObjects` (`POST /?delete`)
    /// request signed with `x-amz-checksum-sha256`.
    pub async fn delete_objects<K: AsRef<str>>(
        &self,
        keys: &[K],
        quiet: bool,
    ) -> Result<BatchDeleteResult, ObjectStoreError> {
        let xml_body = build_delete_objects_xml(keys, quiet)?;
        let checksum_b64 = content_sha256_base64(xml_body.as_bytes());
        let extra_headers = [
            ("content-type", "application/xml"),
            ("x-amz-checksum-sha256", checksum_b64.as_str()),
        ];
        let resp = self
            .execute_with_retries(
                HttpMethod::POST,
                None,
                &[("delete", "")],
                &extra_headers,
                xml_body.as_bytes(),
                true,
            )
            .await?;
        if resp.status != 200 {
            return Err(map_error_response(
                resp.status,
                &self.signer.config.bucket,
                &resp.body,
            ));
        }
        if let Some(err_xml) = detect_s3_200_error(&resp.body) {
            // Note: `<DeleteResult>` can contain per-key `<Error>` blocks; only treat as a
            // top-level S3 error if `<DeleteResult>` is NOT present!
            if core::str::from_utf8(&resp.body)
                .map(|s| !s.contains("<DeleteResult"))
                .unwrap_or(true)
            {
                return Err(map_s3_error_xml(
                    resp.status,
                    &self.signer.config.bucket,
                    &err_xml,
                ));
            }
        }
        let xml = core::str::from_utf8(&resp.body).map_err(|_| {
            ObjectStoreError::CorruptData(String::from(
                "DeleteObjects XML response is not valid UTF-8",
            ))
        })?;
        parse_delete_objects_xml(xml)
    }

    async fn execute_with_retries(
        &self,
        method: HttpMethod,
        key: Option<&str>,
        query: &[(&str, &str)],
        extra_headers: &[(&str, &str)],
        body: &[u8],
        check_xml_200_error: bool,
    ) -> Result<S3HttpResponse, ObjectStoreError> {
        let max_attempts = self.signer.config.max_retries.saturating_add(1);
        let mut backoff = self.signer.config.retry_base_backoff;
        let mut refreshed_expired_token = false;
        let mut attempt = 0usize;

        while attempt < max_attempts {
            let req = self.signer.build_signed_request_at_unix(
                method,
                key,
                query,
                extra_headers,
                body,
                self.clock.unix_now_secs(),
            )?;
            match self.http.send(req).await {
                Ok(resp) => {
                    if !refreshed_expired_token
                        && matches!(resp.status, 400 | 403)
                        && parse_s3_error_xml(&resp.body)
                            .is_some_and(|e| is_expired_token_s3_error_code(&e.code))
                    {
                        refreshed_expired_token = true;
                        if self.refresher.refresh_expired_token().await {
                            continue;
                        }
                    }
                    let retryable_xml_err = if resp.status == 200 && check_xml_200_error {
                        let is_delete_result = core::str::from_utf8(&resp.body)
                            .is_ok_and(|s| s.contains("<DeleteResult"));
                        !is_delete_result
                            && detect_s3_200_error(&resp.body)
                                .is_some_and(|e| is_transient_s3_error_code(&e.code))
                    } else if resp.status >= 400 {
                        parse_s3_error_xml(&resp.body)
                            .is_some_and(|e| is_transient_s3_error_code(&e.code))
                    } else {
                        false
                    };
                    if (is_transient_http_status(resp.status) || retryable_xml_err)
                        && attempt + 1 < max_attempts
                    {
                        self.clock.sleep(backoff).await;
                        backoff = (backoff * 2).min(Duration::from_secs(2));
                        attempt += 1;
                        continue;
                    }
                    return Ok(resp);
                }
                Err(ObjectStoreError::Transient(msg)) => {
                    if !refreshed_expired_token && msg.contains("expired") {
                        refreshed_expired_token = true;
                        if self.refresher.refresh_expired_token().await {
                            continue;
                        }
                    }
                    if attempt + 1 < max_attempts {
                        self.clock.sleep(backoff).await;
                        backoff = (backoff * 2).min(Duration::from_secs(2));
                        attempt += 1;
                        continue;
                    }
                    return Err(ObjectStoreError::Transient(msg));
                }
                Err(non_retryable) => return Err(non_retryable),
            }
        }

        Err(ObjectStoreError::Transient(String::from(
            "S3 request exhausted retry budget",
        )))
    }
}

impl<H: S3HttpClient, C: S3Clock, R: S3TokenRefresher> ObjectStore for S3Client<H, C, R> {
    fn put(
        &self,
        key: &str,
        bytes: Vec<u8>,
        condition: PutCondition,
    ) -> BoxStoreFuture<'_, ObjectMeta> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let cond_header = match &condition {
                PutCondition::Overwrite => None,
                PutCondition::IfNotExists => Some(("if-none-match", String::from("*"))),
                PutCondition::IfMatch(etag) => Some(("if-match", quote_etag(etag))),
            };
            let extra: Vec<(&str, &str)> = cond_header
                .as_ref()
                .map(|(k, v)| vec![(*k, v.as_str())])
                .unwrap_or_default();

            let resp = self
                .execute_with_retries(HttpMethod::PUT, Some(&key_owned), &[], &extra, &bytes, true)
                .await?;
            match resp.status {
                200 | 201 | 204 => {
                    if let Some(err_xml) = detect_s3_200_error(&resp.body) {
                        return Err(map_s3_error_xml(resp.status, &key_owned, &err_xml));
                    }
                    let etag = resp
                        .headers
                        .get("etag")
                        .map(|s| normalize_etag(s))
                        .unwrap_or_default();
                    Ok(ObjectMeta {
                        key: key_owned,
                        etag,
                        size: bytes.len() as u64,
                    })
                }
                code => Err(map_error_response(code, &key_owned, &resp.body)),
            }
        })
    }

    fn get(&self, key: &str) -> BoxStoreFuture<'_, GetObjectOutput> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let resp = self
                .execute_with_retries(HttpMethod::GET, Some(&key_owned), &[], &[], &[], false)
                .await?;
            match resp.status {
                200 => {
                    let etag = resp
                        .headers
                        .get("etag")
                        .map(|s| normalize_etag(s))
                        .unwrap_or_default();
                    let size = resp.body.len() as u64;
                    Ok(GetObjectOutput {
                        bytes: resp.body,
                        etag,
                        size,
                    })
                }
                code => Err(map_error_response(code, &key_owned, &resp.body)),
            }
        })
    }

    fn get_range(&self, key: &str, range: ByteRange) -> BoxStoreFuture<'_, Vec<u8>> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            if range.is_empty() {
                return Err(ObjectStoreError::InvalidConfig(String::from(
                    "empty byte range",
                )));
            }
            let range_hdr = range.to_http_header();
            let resp = self
                .execute_with_retries(
                    HttpMethod::GET,
                    Some(&key_owned),
                    &[],
                    &[("range", range_hdr.as_str())],
                    &[],
                    false,
                )
                .await?;
            match resp.status {
                206 => {
                    if resp.body.len() as u64 != range.len() {
                        return Err(ObjectStoreError::CorruptData(format!(
                            "S3 partial response length {} != requested {}",
                            resp.body.len(),
                            range.len()
                        )));
                    }
                    Ok(resp.body)
                }
                200 => {
                    let start = range.start as usize;
                    let end = range.end_exclusive as usize;
                    if end <= resp.body.len() {
                        Ok(resp.body[start..end].to_vec())
                    } else {
                        Err(ObjectStoreError::CorruptData(String::from(
                            "S3 returned 200 shorter than requested range",
                        )))
                    }
                }
                code => Err(map_error_response(code, &key_owned, &resp.body)),
            }
        })
    }

    fn head(&self, key: &str) -> BoxStoreFuture<'_, ObjectMeta> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let resp = self
                .execute_with_retries(HttpMethod::HEAD, Some(&key_owned), &[], &[], &[], false)
                .await?;
            match resp.status {
                200 => {
                    let etag = resp
                        .headers
                        .get("etag")
                        .map(|s| normalize_etag(s))
                        .unwrap_or_default();
                    let size = resp
                        .headers
                        .get("content-length")
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                    Ok(ObjectMeta {
                        key: key_owned,
                        etag,
                        size,
                    })
                }
                code => Err(map_error_response(code, &key_owned, &resp.body)),
            }
        })
    }

    fn delete(&self, key: &str) -> BoxStoreFuture<'_, ()> {
        let key_owned = key.to_owned();
        Box::pin(async move {
            validate_object_key(&key_owned)?;
            let resp = self
                .execute_with_retries(HttpMethod::DELETE, Some(&key_owned), &[], &[], &[], true)
                .await?;
            match resp.status {
                200 | 202 | 204 => {
                    if let Some(err_xml) = detect_s3_200_error(&resp.body) {
                        return Err(map_s3_error_xml(resp.status, &key_owned, &err_xml));
                    }
                    Ok(())
                }
                404 => Ok(()),
                code => Err(map_error_response(code, &key_owned, &resp.body)),
            }
        })
    }

    fn list_prefix(&self, prefix: &str) -> BoxStoreFuture<'_, Vec<ObjectMeta>> {
        let prefix_owned = prefix.to_owned();
        Box::pin(async move {
            let mut results = Vec::new();
            let mut continuation: Option<String> = None;

            for _ in 0..MAX_LIST_PAGES {
                let mut query: Vec<(&str, &str)> =
                    vec![("encoding-type", "url"), ("list-type", "2")];
                if !prefix_owned.is_empty() {
                    query.push(("prefix", prefix_owned.as_str()));
                }
                if let Some(ref tok) = continuation {
                    query.push(("continuation-token", tok.as_str()));
                }

                let resp = self
                    .execute_with_retries(HttpMethod::GET, None, &query, &[], &[], true)
                    .await?;
                if resp.status != 200 {
                    return Err(map_error_response(resp.status, &prefix_owned, &resp.body));
                }
                if let Some(err_xml) = detect_s3_200_error(&resp.body) {
                    return Err(map_s3_error_xml(resp.status, &prefix_owned, &err_xml));
                }

                let xml = core::str::from_utf8(&resp.body).map_err(|_| {
                    ObjectStoreError::CorruptData(String::from(
                        "ListObjectsV2 XML response is not valid UTF-8",
                    ))
                })?;
                let (mut page_items, next_token) = parse_list_objects_v2_xml(xml)?;
                results.append(&mut page_items);
                match next_token {
                    Some(tok) if !tok.is_empty() => continuation = Some(tok),
                    _ => return Ok(results),
                }
            }
            Err(ObjectStoreError::CorruptData(format!(
                "ListObjectsV2 exceeded {MAX_LIST_PAGES} pages without completing"
            )))
        })
    }
}
