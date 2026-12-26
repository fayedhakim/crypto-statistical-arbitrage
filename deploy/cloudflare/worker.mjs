// Cloudflare is the clock. GitHub runs Python and persists the paper account.
export default {
  async scheduled(event, env) {
    if (!env.GITHUB_DISPATCH_TOKEN) {
      throw new Error("GITHUB_DISPATCH_TOKEN is missing");
    }
    const time = new Date(event.scheduledTime).toISOString();
    const path = `repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/actions/workflows/paper-trading.yml/dispatches`;
    const response = await fetch(`https://api.github.com/${path}`, {
      method: "POST",
      headers: {
        Accept: "application/vnd.github+json",
        Authorization: `Bearer ${env.GITHUB_DISPATCH_TOKEN}`,
        "Content-Type": "application/json",
        "User-Agent": "CryptoStatArb-Cloudflare-Scheduler",
        "X-GitHub-Api-Version": "2026-03-10",
      },
      body: JSON.stringify({
        ref: env.GITHUB_REF,
        inputs: { scheduled_for: time },
      }),
    });
    if (!response.ok) {
      throw new Error(`GitHub rejected dispatch for ${time} (HTTP ${response.status})`);
    }
    console.log(`GitHub accepted the dispatch for ${time} (HTTP ${response.status})`);
  },
};
