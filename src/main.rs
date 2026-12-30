use std::env;
use std::net::SocketAddr;
use std::sync::Arc;

use sqlx::postgres::PgPoolOptions;
use tokio::net::TcpListener;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use llm_gateway::cache::SemanticCache;
use llm_gateway::config::{AppConfig, parse_api_keys};
use llm_gateway::middleware::rate_limit::RateLimiter;
use llm_gateway::usage::UsageLogger;
use llm_gateway::{AppState, build_providers, build_router};

#[tokio::main]
async fn main() {
    let _ = dotenvy::dotenv();

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("llm_gateway=info")),
        )
        .init();

    let config_path = env::var("CONFIG_PATH").unwrap_or_else(|_| "config.toml".to_string());
    let config = match AppConfig::load_from_path(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            error!("startup failed: {err}");
            std::process::exit(1);
        }
    };

    let raw_keys = match env::var("GATEWAY_KEYS") {
        Ok(val) => val,
        Err(_) => {
            error!("startup failed: GATEWAY_KEYS environment variable is required");
            std::process::exit(1);
        }
    };

    let api_keys = match parse_api_keys(&raw_keys) {
        Ok(keys) => keys,
        Err(err) => {
            error!("startup failed: {err}");
            std::process::exit(1);
        }
    };

    let usage_logger = match env::var("DATABASE_URL") {
        Ok(db_url) if !db_url.trim().is_empty() => match PgPoolOptions::new()
            .max_connections(10)
            .connect(&db_url)
            .await
        {
            Ok(pool) => {
                if let Err(err) = sqlx::migrate!("./migrations").run(&pool).await {
                    error!("startup failed: database migration failed: {err}");
                    std::process::exit(1);
                }
                info!("connected to PostgreSQL and applied migrations");
                UsageLogger::new(Some(pool))
            }
            Err(err) => {
                error!("startup failed: failed to connect to PostgreSQL: {err}");
                std::process::exit(1);
            }
        },
        _ => {
            warn!("DATABASE_URL not set; usage logs will be emitted to tracing output only");
            UsageLogger::noop()
        }
    };

    let providers = match build_providers(&config) {
        Ok(p) => p,
        Err(err) => {
            error!("startup failed: {err}");
            std::process::exit(1);
        }
    };

    let addr: SocketAddr = match format!("{}:{}", config.server.host, config.server.port).parse() {
        Ok(a) => a,
        Err(err) => {
            error!("startup failed: invalid bind address: {err}");
            std::process::exit(1);
        }
    };

    let cache = match SemanticCache::from_config(&config.cache) {
        Ok(c) => {
            if c.is_enabled() {
                info!("semantic cache enabled (collection: {})", c.collection());
            } else {
                info!("semantic cache disabled (default)");
            }
            c
        }
        Err(err) => {
            warn!("semantic cache disabled due to init error: {err}");
            SemanticCache::disabled()
        }
    };

    let key_count = api_keys.len();
    let rate_limiter = RateLimiter::new(config.rate_limit.requests_per_minute);
    let state = AppState {
        config: Arc::new(config),
        providers: Arc::new(providers),
        api_keys: Arc::new(api_keys),
        usage_logger,
        rate_limiter,
        cache,
    };

    let app = build_router(state);
    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) => {
            error!("failed to bind {addr}: {err}");
            std::process::exit(1);
        }
    };

    info!("llm-gateway listening on http://{addr} ({key_count} API key(s) loaded)");

    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        error!("server error: {err}");
        std::process::exit(1);
    }

    info!("llm-gateway shut down cleanly");
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            error!("failed to install Ctrl+C handler: {err}");
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(err) => {
                error!("failed to install SIGTERM handler: {err}");
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
