//! Optional `#![no_std]` bridge connecting [`cloud_auth_core`] AWS credential
//! providers (`IMDSv2`, `ECS`, `EKS Pod Identity`, `IRSA STS`, `Env`) to
//! [`crate::S3CredentialsProvider`] and [`crate::S3TokenRefresher`].
//!
//! Shared identically by bare-metal UEFI (`glommio-metal-net`), Linux `io_uring`
//! Glommio (`glommio-object-store`), and Tokio (`s3-tokio`).

use alloc::{string::String, sync::Arc};
use core::fmt;

pub use cloud_auth_core::{
    AuthClock, AuthHttpClient, AuthHttpRequest, AuthHttpResponse, AwsAuthConfig, AwsCredentials,
    AwsCredentialsBackend, AwsCredentialsClient,
};

use crate::{ResolvedS3Credentials, S3CredentialsProvider, S3TokenRefresher};

/// Adapts a lock-fast [`AwsCredentials`] reader closure (for example from
/// [`AwsCredentialsClient::credentials_reader`] or `glommio_auth::AwsCredentialsSource::credentials_reader`)
/// into an [`S3CredentialsProvider`] suitable for [`crate::S3CoreConfig::with_provider`].
#[must_use]
pub fn aws_credentials_reader_to_s3_provider(
    reader: Arc<dyn Fn() -> Result<AwsCredentials, String> + Send + Sync>,
) -> S3CredentialsProvider {
    Arc::new(move || {
        let creds = reader()?;
        let mut resolved = ResolvedS3Credentials::new(
            creds.access_key_id.clone(),
            creds.secret_access_key.clone(),
        );
        if let Some(ref tok) = creds.session_token {
            resolved = resolved.with_session_token(tok.clone());
        }
        Ok(resolved)
    })
}

/// Bridges an [`AwsCredentialsClient`]'s lock-fast credential reader directly
/// into an [`S3CredentialsProvider`] suitable for [`crate::S3CoreConfig::with_provider`].
#[must_use]
pub fn aws_credentials_to_s3_provider<H, C>(
    client: &AwsCredentialsClient<H, C>,
) -> S3CredentialsProvider
where
    H: AuthHttpClient,
    C: AuthClock + Clone + fmt::Debug + 'static,
{
    aws_credentials_reader_to_s3_provider(client.credentials_reader())
}

/// Reactive [`S3TokenRefresher`] backed by an [`AwsCredentialsClient`] so
/// [`crate::S3Client`] automatically re-fetches IMDSv2 / ECS / STS credentials
/// whenever S3 responds with `ExpiredToken` / `InvalidToken`.
#[derive(Clone, Debug)]
pub struct AwsTokenRefresher<H, C> {
    client: AwsCredentialsClient<H, C>,
}

impl<H, C> AwsTokenRefresher<H, C> {
    /// Wraps `client` as an [`S3TokenRefresher`].
    #[must_use]
    pub const fn new(client: AwsCredentialsClient<H, C>) -> Self {
        Self { client }
    }

    /// Borrows the underlying [`AwsCredentialsClient`].
    #[inline]
    #[must_use]
    pub const fn client(&self) -> &AwsCredentialsClient<H, C> {
        &self.client
    }
}

impl<H, C> S3TokenRefresher for AwsTokenRefresher<H, C>
where
    H: AuthHttpClient + fmt::Debug + 'static,
    C: AuthClock + Clone + fmt::Debug + 'static,
{
    async fn refresh_expired_token(&self) -> bool {
        self.client.refresh_now().await.is_ok()
    }
}
