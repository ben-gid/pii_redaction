# AWS ECS Fargate deployment (July–December 2026)

This API ran on AWS ECS Fargate before moving to Google Cloud Run. The AWS accounts are closed, so this page keeps the record.

**How it worked:** a push to `main` built the Docker image, pushed it to Amazon ECR, rendered a new ECS task definition and rolled it out to a Fargate service. A scheduled GitHub Actions job kept the Cloudflare DNS record pointed at the running task's public IP and sent failure alerts through Amazon SNS.

**Why it moved:** Fargate bills for every hour a task runs. Cloud Run scales to zero, which suits a demo with little traffic.

| Ran | Region | Evidence |
|---|---|---|
| Jul 1 – Nov 17, 2026 | `us-west-2` | [Workflow run](https://github.com/ben-gid/pii_redaction/actions/runs/40395996509) · [saved log](deploy-2026-10-26-us-west-2.log) |
| Nov 18 – Dec 18, 2026 | `us-east-2` | [Workflow run](https://github.com/ben-gid/pii_redaction/actions/runs/44411930740) · [saved log](deploy-2026-11-18-us-east-2.log) |

**Code as deployed:** [`cd.yml`](https://github.com/ben-gid/pii_redaction/blob/3beb3a99a0bf7eecad5360907d1e85fa62dc637b/.github/workflows/cd.yml) (ECR and ECS deploy) and [`dns-sync.yml`](https://github.com/ben-gid/pii_redaction/blob/3beb3a99a0bf7eecad5360907d1e85fa62dc637b/.github/workflows/dns-sync.yml) (DNS sync and SNS alerts). The [`us-west-2` version](https://github.com/ben-gid/pii_redaction/blob/7578eaabb577e6e946a1fd75d63c2ccd64c09b5f/.github/workflows/cd.yml) signed in to AWS with OIDC instead of stored keys.

The logs are copies of the GitHub Actions output, saved because GitHub deletes workflow logs over time.
