# On-demand Fly deployment

The reviewed deployment profile uses one `performance-1x` Machine with 4096 MiB
of RAM in San Jose. The persistent data volume holds experiments, checkpoints,
and recommendation exports.

The December 3, 2026 promotion updated the existing serving Machine
`78410e9cee7928` on verified volume `vol_rnz0j1xm8gxgnk0r`. The promotion
workflow verified the candidate and handed the Machine back to public routing
in the stopped state. A subsequent public visit successfully woke the website
and displayed the current 775-experiment dataset.

## Normal use

Open the website to start a stopped Machine. The first visit includes server
startup time. A recommendation continues in its separate worker after the
browser closes. The saved job URL restores progress and completed results.

The server stops after 600 seconds with no connected browser and no queued,
starting, running, or cancelling work. An untouched browser tab navigates to a
static pause page after 600 seconds without input. That page has a Resume link
and no background requests or WebSocket. Under normal browser scheduling, an
unattended tab therefore permits shutdown after about 20 minutes. Closing the
last connected browser permits shutdown after about 10 minutes. The server
idle interval starts after both the last browser disconnect and final job
completion, whichever occurs later. A job finishing 30 minutes after a tab
closes therefore permits shutdown around 40 minutes after the tab closed.

There is no scheduled wake. An ordinary request to the website starts a stopped
Machine when the lab needs a recommendation.

Save form changes before leaving. Pausing a tab discards unsaved form entries.
Browser freezing or timer throttling can delay the client pause. Closing the
tab avoids reliance on its inactivity timer.

## Why proxy autostop is off

`auto_stop_machines = "off"` is intentional. Fly Proxy sees network activity,
not the lifetime of a detached scientific worker. The application supervisor
controls shutdown instead. It acquires the existing admission and compute locks,
checks worker identity and execution locks, stops the web process, and exits
successfully. `auto_start_machines = true`, `min_machines_running = 0`, and
`restart.policy = "on-failure"` allow a clean idle exit to remain stopped and
the next request to wake the Machine. Crashes retain bounded restart behavior.

Internal health probes and automatic UI progress updates do not count as human
activity. External requests to the public app still invoke Fly autostart. A
continuous external uptime monitor is therefore incompatible with spending
almost the entire week stopped.

## Deployment and evidence

The public deployment workflow overlays reviewed source changes onto the pinned
private runtime image. It verifies source hashes, the installed entrypoint,
the exact resource/lifecycle configuration, and the original volume identity.
The idle adapter targets the existing Streamlit 1.58.0 runtime and checks the
required capabilities before promotion.

The isolated validation uses a disposable snapshot copy. Two identical real
recommendation requests verify scientific repeatability. The second runs with
the real web supervisor and no browser session, outlasting a shortened idle
deadline. Validation then requires natural shutdown, restart, byte-identical
saved results, unchanged source input, and another natural shutdown using the
copied production job directory. Synthetic browser tests separately check
inactivity, human input, automatic polling, and the non-reconnecting pause page.
Both real requests completed without an out-of-memory termination. Each used
775 source records, 772 eligible records, three exclusions, and the full
classifier acquisition path.

Runtime receipts are stored under `checkpoints/jobs/runtime` on the persistent
volume. They contain operational state rather than experiment contents. A
stale or unreadable session monitor or work record prevents an unproven idle
shutdown. Review the operational receipt and logs if shutdown does not occur.

## Current promotion and volume history

The December 3 resource diagnostic confirmed a memory-capacity rejection on
the original host. A later attempted volume fork failed before creating a
destination Machine. During recovery, the same serving Machine became attached
to replacement volume `vol_rnz0j1xm8gxgnk0r`. The original volume
`vol_491x968wyd7y8k5r` was subsequently observed detached and in
`pending_destroy` state. The replacement's origin was not independently
established: the inspected event data did not contain a true `migrated` flag.

A separate read-only diagnostic verified the replacement before promotion.
The current configuration matched the historical configuration after changing
only the mounted volume ID. Source files, installed entrypoint, runtime,
775-row workbook, recommendation request, campaign state, and private
validation and prepared records matched the retained evidence. The encrypted
5 GB replacement volume preserved the observed backup policy. Health checks
passed and no active or uncertain jobs were present.

The successful route, `scripts/promote_replacement_host.py`, updated this same
Machine to the previously validated immutable candidate and 4 GB performance
profile. It performed no additional volume fork or scientific run. The prior
admission fence remained in place through candidate verification. The new
execution used its own lease and audit owner while retaining the historical
validation and fence provenance.

The promotion verified the exact replacement identity and configuration,
source, input, request, campaign, supervisor capabilities, and unchanged
historical receipt. It then released the prior fence, stopped the Machine,
and restored public routing for automatic wake. Automatic rollback was closed
before admission release. Prepared and verified promotion records are retained
under `checkpoints/deployments/<execution-owner>/`; the original scientific
receipt remains under `checkpoints/deployments/27db59ef8cdc5f09/validated.json`.

The deployment uses one serving Machine and the verified replacement volume.
There is no separate stopped rollback Machine. The historical volume in
`pending_destroy` is not an operational rollback copy or a second active data
volume. Its destruction timing and any remaining resource charges are governed
by Fly's resource state and billing.

While the transition manifest is enabled, the ordinary deployment workflow
skips its live steps. The older migration route still requires volume
`vol_491x968wyd7y8k5r` and fails closed against the current
replacement. The one-time replacement promotion is separately guarded and
also refuses a repeated promotion once the original runtime has changed.
Later releases require a reviewed manifest for the current serving Machine,
volume, and runtime.

Check the Machine state through the Fly dashboard or Machines API after the
idle interval. Requesting the application itself wakes a stopped Machine.
Compute billing stops while the Machine is stopped. Root filesystem, volume,
snapshot, and any other retained resource charges follow Fly's pricing.

## Sources

- [Fly autostop and autostart](https://docs.fly.io/reference/fly-proxy-autostop-autostart)
- [Fly restart policy](https://docs.fly.io/machines/guides-examples/machine-restart-policy)
- [Fly resource pricing](https://docs.fly.io/about/pricing)
- [Fly volume forks](https://docs.fly.io/volumes/volume-manage)
- [Confirmed capacity diagnostic](https://github.com/ethanptruong/lvmof-surrogate/actions/runs/47190401759)
- [Completed scientific and idle validation](https://github.com/ethanptruong/lvmof-surrogate/actions/runs/47199111100)
- [Read-only replacement identity diagnostic](https://github.com/ethanptruong/lvmof-surrogate/actions/runs/47208626896)
- [Successful same-Machine promotion](https://github.com/ethanptruong/lvmof-surrogate/actions/runs/47210105088)

Configuration and promotion verified on December 3, 2026, using promotion
commit `6fe8bfffa996105da31dd55f978bee151cf3f846`. Runtime receipts and the Fly
Machine state establish subsequent idle shutdown without waking the website.
