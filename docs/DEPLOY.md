# Single-owner deployment

The Vercel build serves a recorded Arbon study, vehicle playback, and comparison and transfer results. Supabase is optional. Its Auth and Postgres queue connect one authorized owner to a dedicated Python worker. Training runs wherever that worker is running. Hosting the viewer alone does not supply a SUMO or GPU worker. The workflow does not provision resources or apply database migrations.

## Public viewer

Import this repository into Vercel using its root directory and the supplied vercel.json. Leave Supabase variables unset for a recorded viewer. The public frontend never receives a database secret, Grafana token or Modal credentials.

## Configure owner access

1. Use a dedicated Supabase project. Apply [the migration](../supabase/migrations/202612290001_odlab.sql) once in the SQL editor. Create a confirmed email/password account in Auth. Disable public registration for this private lab.
2. Substitute the Auth user UUID and execute the following in the SQL editor.

```sql
insert into public.od_lab_owner(uid) values ('YOUR-AUTH-USER-UUID');
```

3. Set SUPABASE_URL, ODLAB_OWNER_ID and SUPABASE_SECRET_KEY in the private worker environment. Use the project URL, the same UUID and a server-only key. Do not include that secret in GitHub, the frontend, Vercel or screenshots. Set the environment through a process manager or secret store. Run the worker from a dedicated checkout with the Python dependencies and SUMO available.

```sh
source .venv/bin/activate
python -m odlab.worker
```

Use one worker and persistent local disk for .runs. Only the designated account should have access to that directory's studies. The bridge accepts a small allowlist of operations. Requests wait up to 90 seconds to be claimed. Responses expire during worker cleanup after about one hour. The queue contains scientific inputs and outputs. A worker crash can leave an interrupted request. Check study history before resubmitting. Session credentials stay in page memory. Sign in again after expiry. Keep this service private. Multi-user isolation, quotas, distributed recovery, MFA and managed compute are outside this pilot.

### Recovering from interruptions

Keep the CPU terminal open during a network outage. The worker backs off from 2 to 30 seconds and reports reconnection. Grafana events are best effort. The console shows the last request status. “Replied” confirms an exchange and does not measure current uptime.

The worker records its claim and then its completed reply under the private runs directory in `.queue/<host>/<owner>/pending.json`. Keep this directory private. Restart the same launcher in the same workspace to deliver a pending reply. The worker compares the claim before updating the row. It never dispatches that saved operation again. Only one local process can own the same queue directory.

A crash before the reply was saved leaves the outcome uncertain. The worker attempts to mark its own interrupted request as failed on restart. Check the library and active studies before submitting again. Training runs in a separate thread. For interrupted CPU training, use the [study recovery controls](../README.md#resuming-cpu-studies) after restarting the worker. A browser timeout does not cancel a job. Read retries keep the same request ID. An unconfirmed submission requires checking the library first.

For an offline recovery test, run `python -m pytest tests/test_recovery.py` and `cd web && node --test queue.test.mjs`. For a live check, save a uniquely named draft, reopen it, restart the idle worker, then verify the same draft appears once.

## CI and release

Create a dedicated Vercel project. For a CI-gated production release, avoid a second automatic Git integration on the same project. Configure repository variables VERCEL_ORG_ID and VERCEL_PROJECT_ID, and store VERCEL_TOKEN as a GitHub production environment secret. Restrict production to main. Use the two optional repository variables ODLAB_SUPABASE_URL and ODLAB_PUBLISHABLE_KEY for the owner login. Only the sb_publishable_ key belongs in the client.

[GitHub Actions](../.github/workflows/lab.yml) runs Python, SUMO, TypeScript and rendering tests. It creates the static build artifact and deploys that exact artifact only after checks pass on main with a project ID configured. Without credentials the build is useful as a recorded viewer. A direct Vercel build uses vercel.json with the same optional public variables.

Check the deployment signed out first. Test the owner login, run a small Micro job, check epoch logs and compare a held-out case. Confirm a second Auth user cannot read or insert requests. Review [Supabase keys](https://supabase.com/docs/guides/getting-started/api-keys), [data access](https://supabase.com/docs/guides/database/secure-data) and [Vercel external pipelines](https://vercel.com/docs/git/external-pipelines).

## Persistent cloud worker

Use a dedicated Linux host with Docker Compose. In an untracked .env.worker file, set SUPABASE_URL, SUPABASE_SECRET_KEY and ODLAB_OWNER_ID. Keep the storage volume private and backed up. Start one instance with `docker compose up --build -d worker`. It connects outbound only. Inspect the logs, then verify a draft can be saved and reopened after a restart. Avoid running a second worker against this queue.

## Optional GPU backend

Training is CPU-only by default. No client payload can select GPU. To provision later, install modal==1.6.4, authenticate with the intended Modal workspace and deploy cloud_gpu.py via Modal CLI. The function has no public HTTP route. After separately approving costs and testing, provision MODAL_TOKEN_ID and MODAL_TOKEN_SECRET on the worker and set both TRAFFICHUB_ALLOW_GPU=yes and TRAFFICHUB_COMPUTE=modal. Restart the worker. Each neural fit now streams epoch batches from Modal, returning predictions and a CPU-loadable checkpoint. SUMO, baselines, replay and inference stay on the worker. Revert to cpu and no to disable future submissions. Cancellation can lag behind a running remote fit.

Before offering paid training, replace the owner-only gate with verified user entitlements, isolated storage, server-side budget reservation and reconciliation. The switch is worker-wide. There is no billing integration.

## Monitoring

Create a logs-write credential for Grafana Cloud Loki. Configure GRAFANA_LOKI_URL (HTTPS Loki push endpoint ending in /loki/api/v1/push), GRAFANA_LOKI_USER and GRAFANA_LOKI_TOKEN in .env.worker. Import docs/grafana.json and choose the Loki data source. Check for a heartbeat, then run an owner CPU study and verify the completion event. Configure absence alerts for sustained missing heartbeats. Delivery is best effort. Event fields exclude payloads, project names, tokens and user identities.

## Mac worker with GPU disabled

For a private installation on a dedicated Supabase Free project, apply the migration and register the owner as above. Keep public registration disabled. Build the viewer with only the project URL and publishable key. Check the plan and quotas before connecting any services.

Activate the local Python environment and run `python -m odlab.cpu_worker` from the repository root. The interactive launcher requests the project URL, public key and a separate hidden worker secret. It verifies anonymous restrictions and owner membership, clears inherited Modal configuration and pins execution to CPU. It asks about Grafana separately. Decline unless the destination is a verified free stack. Credentials must be entered again at restart. No worker secrets belong in Vercel.

Keep one terminal running and the Mac awake while using the hosted console. Stop with Ctrl+C after training finishes. Back up `.runs/hosted/<project-host>/<owner-uuid>/` for continuity. Local experiments remain in the separate default workspace. If the computer sleeps, reload the library and check for existing jobs before submitting again.
