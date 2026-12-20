// SPDX-License-Identifier: LicenseRef-Sunbeam-Source-Available
mod server;

use rmcp::{
    ServiceExt,
    transport::stdio,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let server = server::CallgraphMcpServer::new();
    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
