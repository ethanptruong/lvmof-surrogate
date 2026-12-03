# On-demand Fly deployment

The reviewed deployment profile uses one `performance-1x` Machine with 4096 MiB
of RAM in San Jose. The persistent data volume holds experiments, checkpoints,
and recommendation exports.

## Normal use

Open the website to start a stopped Machine. The first visit includes server
startup time. A recommendation continues in its separate worker after the
browser closes. The saved job URL restores progress and completed results.

The server stops after 600 seconds with no connected browser and no queued,
starting, running, or cancelling work. An untouched browser tab navigates to a
static pause page after 600 seconds without input. That page has a Resume link
and no background requests or WebSocket. Under normal browser scheduling, an
unattended tab therefore permits shutdown after about 20 minutes. Closing the
tab permits shutdown after about 10 minutes. A running calculation extends
those times until the calculation finishes.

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

Runtime receipts are stored under `checkpoints/jobs/runtime` on the persistent
volume. They contain operational state rather than experiment contents. A
stale or unreadable session monitor or work record prevents an unproven idle
shutdown. Review the operational receipt and logs if shutdown does not occur.

## Host transition after a capacity error

The December 3 resource diagnostic confirmed a memory-capacity rejection on
the original host. The reviewed transition driver is separate from the ordinary
deployment path. Its exact source Machine, source volume, immutable image, and
capacity evidence are pinned in `scripts/compass-host-transition.json`.

The transition runs fresh scientific and idle validation before changing live
routing. Private proof is saved under
`checkpoints/deployments/<owner>/validated.json` on the original volume. The
driver then blocks new jobs and data edits, verifies no active work, removes
the original Machine from routing, and stops it. It forks the original volume
onto another host sized for the reviewed CPU and memory profile. The disposable
validation volume is never promoted.

Before starting the application, a private check compares every copied file's
bytes, paths, ownership, permissions, and symbolic links. The destination stays
outside public routing through source, input, health, and supervisor checks.
The serving handoff starts with the destination stopped and ready for autostart.
Prepared and verified transition records accompany the validation receipt.

The original Machine and volume are retained, stopped and outside request
routing. They are a point-in-time rollback copy, not a synchronized replica.
After public handoff begins, the driver refuses automatic rollback to this old
copy because new experiments or results might already exist on the destination.
Retained volumes and stopped root filesystems still incur storage charges.

While the transition manifest is enabled, the ordinary deployment workflow
skips its live steps. The transition workflow owns the full validation and
deployment path. The driver is pinned to the original source and fails closed
on a repeated transition after successful handoff. Later releases require a
reviewed manifest for the new serving Machine and volume.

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

Configuration and behavior reviewed on December 3, 2026. Deployment receipts
and live verification establish whether a particular release is active.
