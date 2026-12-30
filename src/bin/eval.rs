use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Debug, Parser)]
#[command(
    name = "eval",
    about = "Run a JSONL evaluation dataset against llm-gateway model aliases"
)]
struct Args {
    /// Gateway base URL (e.g. http://127.0.0.1:8080)
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,

    /// Gateway Bearer API key
    #[arg(long, env = "GATEWAY_KEY")]
    api_key: String,

    /// Path to JSONL dataset file
    #[arg(long, default_value = "eval/dataset.jsonl")]
    dataset: PathBuf,

    /// Comma-separated model aliases to evaluate
    #[arg(long, value_delimiter = ',', default_value = "fast")]
    models: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct EvalItem {
    id: String,
    prompt: String,
    expected_contains: String,
}

#[derive(Debug, Serialize)]
struct ChatReq<'a> {
    model: &'a str,
    stream: bool,
    messages: [Msg<'a>; 1],
}

#[derive(Debug, Serialize)]
struct Msg<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatResp {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct Usage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct StatsResp {
    #[serde(default)]
    total_cost_usd: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: RespMsg,
}

#[derive(Debug, Deserialize)]
struct RespMsg {
    content: String,
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let content = match fs::read_to_string(&args.dataset) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("failed to read dataset {}: {err}", args.dataset.display());
            std::process::exit(1);
        }
    };

    let mut items = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<EvalItem>(trimmed) {
            Ok(item) => items.push(item),
            Err(err) => {
                eprintln!("invalid JSONL at line {}: {err}", idx + 1);
                std::process::exit(1);
            }
        }
    }

    let client = Client::new();
    let endpoint = format!("{}/v1/chat/completions", args.url.trim_end_matches('/'));
    let stats_endpoint = format!("{}/v1/stats", args.url.trim_end_matches('/'));

    println!(
        "model,total,passed,accuracy,prompt_tokens,completion_tokens,cost_usd,avg_latency_ms,p95_latency_ms"
    );
    for model in &args.models {
        let cost_before = fetch_total_cost(&client, &stats_endpoint, &args.api_key).await;
        let mut passed = 0usize;
        let mut prompt_tokens = 0u64;
        let mut completion_tokens = 0u64;
        let mut latencies: Vec<f64> = Vec::with_capacity(items.len());

        for item in &items {
            let start = Instant::now();
            let req_body = ChatReq {
                model,
                stream: false,
                messages: [Msg {
                    role: "user",
                    content: &item.prompt,
                }],
            };

            let resp = client
                .post(&endpoint)
                .header("authorization", format!("Bearer {}", args.api_key))
                .json(&req_body)
                .send()
                .await;

            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            latencies.push(elapsed_ms);

            match resp {
                Ok(r) if r.status().is_success() => {
                    if let Ok(parsed) = r.json::<ChatResp>().await {
                        if let Some(u) = parsed.usage {
                            prompt_tokens += u64::from(u.prompt_tokens);
                            completion_tokens += u64::from(u.completion_tokens);
                        }
                        let text = parsed
                            .choices
                            .first()
                            .map(|c| c.message.content.as_str())
                            .unwrap_or("");
                        if text
                            .to_ascii_lowercase()
                            .contains(&item.expected_contains.to_ascii_lowercase())
                        {
                            passed += 1;
                        }
                    }
                }
                Ok(r) => {
                    eprintln!("model={model} id={} HTTP {}", item.id, r.status());
                }
                Err(err) => {
                    eprintln!("model={model} id={} error: {err}", item.id);
                }
            }
        }

        let cost_after = fetch_total_cost(&client, &stats_endpoint, &args.api_key).await;
        let cost_str = match (cost_before, cost_after) {
            (Some(b), Some(a)) if a >= b => format!("{:.6}", a - b),
            (None, Some(a)) => format!("{a:.6}"),
            _ => "null".to_string(),
        };

        let total = items.len();
        let accuracy = if total == 0 {
            0.0
        } else {
            passed as f64 / total as f64
        };
        let avg = if latencies.is_empty() {
            0.0
        } else {
            latencies.iter().sum::<f64>() / latencies.len() as f64
        };
        latencies.sort_by(|a, b| a.total_cmp(b));
        let p95 = if latencies.is_empty() {
            0.0
        } else {
            let idx = ((latencies.len() - 1) as f64 * 0.95).ceil() as usize;
            latencies[idx]
        };

        println!(
            "{model},{total},{passed},{accuracy:.4},{prompt_tokens},{completion_tokens},{cost_str},{avg:.2},{p95:.2}"
        );
    }
}

async fn fetch_total_cost(client: &Client, url: &str, api_key: &str) -> Option<f64> {
    let resp = client
        .get(url)
        .header("authorization", format!("Bearer {api_key}"))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<StatsResp>().await.ok()?.total_cost_usd
}
