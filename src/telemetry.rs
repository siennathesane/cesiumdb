//! OpenTelemetry instrumentation for CesiumDB
//!
//! This module provides comprehensive observability through OpenTelemetry,
//! including distributed tracing, metrics, and performance monitoring.
//!
//! # Usage
//!
//! Initialize telemetry at application startup:
//!
//! ```ignore
//! let _guard = cesiumdb::telemetry::init();
//! // ... use CesiumDB ...
//! ```
//!
//! # Zero-Cost Abstraction
//!
//! When the "telemetry" feature is disabled, all instrumentation compiles away
//! to zero overhead. When enabled, overhead is minimal (<5% typical workloads).

#[cfg(feature = "telemetry")]
use opentelemetry::global;
#[cfg(feature = "telemetry")]
use opentelemetry_sdk::trace::{
    RandomIdGenerator,
    Sampler,
    SdkTracerProvider,
};

/// Guard that ensures telemetry is properly flushed on drop
pub struct TelemetryGuard {
    #[cfg(feature = "telemetry")]
    provider: Option<SdkTracerProvider>,
}

impl Drop for TelemetryGuard {
    fn drop(&mut self) {
        #[cfg(feature = "telemetry")]
        if let Some(provider) = self.provider.take() {
            // Flush all pending spans and shut the provider down
            if let Err(e) = provider.shutdown() {
                eprintln!("telemetry provider shutdown failed: {e}");
            }
        }
    }
}

/// Initialize OpenTelemetry with a basic tracer provider
///
/// **Note**: This creates a local tracer provider without an exporter.
/// To send traces to a backend like Jaeger or Tempo, you must configure
/// your own exporter externally using `init_with_provider()`.
///
/// # Example
///
/// ```rust,no_run
/// # #[cfg(feature = "telemetry")]
/// # {
/// use cesiumdb::telemetry;
///
/// let _guard = telemetry::init();
/// // ... use CesiumDB ...
/// // Spans are generated but not exported
/// # }
/// ```
///
/// For full telemetry with an external backend, see:
/// https://docs.rs/opentelemetry-otlp for OTLP exporter setup
#[cfg(feature = "telemetry")]
pub fn init() -> TelemetryGuard {
    // Create a basic tracer provider without an exporter
    // Spans are generated but not exported anywhere
    let provider = SdkTracerProvider::builder()
        .with_sampler(Sampler::AlwaysOn)
        .with_id_generator(RandomIdGenerator::default())
        .with_resource(
            opentelemetry_sdk::Resource::builder()
                .with_attribute(opentelemetry::KeyValue::new("service.name", "cesiumdb"))
                .build(),
        )
        .build();

    global::set_tracer_provider(provider.clone());

    TelemetryGuard {
        provider: Some(provider),
    }
}

/// Initialize OpenTelemetry with a custom tracer provider
///
/// This allows advanced users to configure their own exporters, samplers, etc.
///
/// # Example
///
/// ```rust,no_run
/// # #[cfg(feature = "telemetry")]
/// # {
/// use cesiumdb::telemetry;
/// use opentelemetry_sdk::trace::TracerProvider;
///
/// let provider = TracerProvider::builder()
///     // ... custom configuration ...
///     .build();
///
/// let _guard = telemetry::init_with_provider(provider);
/// # }
/// ```
#[cfg(feature = "telemetry")]
pub fn init_with_provider(provider: SdkTracerProvider) -> TelemetryGuard {
    global::set_tracer_provider(provider.clone());
    TelemetryGuard {
        provider: Some(provider),
    }
}

/// No-op initialization when telemetry feature is disabled
#[cfg(not(feature = "telemetry"))]
pub fn init() -> TelemetryGuard {
    TelemetryGuard {}
}

/// Create a debug span (only active when telemetry feature is enabled)
///
/// This macro handles both span creation and entry, avoiding unit value
/// warnings. Usage: `telemetry_span!("span_name", field = value);`
#[macro_export]
macro_rules! telemetry_span {
    ($name:expr $(, $($fields:tt)*)?) => {{
        #[cfg(feature = "telemetry")]
        {
            let _span = tracing::debug_span!($name $(, $($fields)*)?);
            let _guard = _span.entered();
        }
    }};
}

/// Record an event in the current span
#[macro_export]
macro_rules! telemetry_event {
    ($($fields:tt)*) => {{
        #[cfg(feature = "telemetry")]
        {
            tracing::event!(tracing::Level::DEBUG, $($fields)*);
        }
    }};
}

/// Instrument a function with a tracing span
///
/// When telemetry is disabled, this compiles to a no-op.
#[macro_export]
macro_rules! instrument {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident $(<$($generic:tt),*>)?($($arg:tt)*) $(-> $ret:ty)? $body:block
    ) => {
        #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
        $(#[$meta])*
        $vis fn $name $(<$($generic),*>)?($($arg)*) $(-> $ret)? $body
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_telemetry_guard_drop() {
        // Just ensure it compiles and doesn't panic
        let _guard = TelemetryGuard {
            #[cfg(feature = "telemetry")]
            provider: None,
        };
    }
}
