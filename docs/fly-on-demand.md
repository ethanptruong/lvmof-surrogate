# On-demand Fly deployment

The reviewed deployment profile uses one `performance-1x` Machine with 4096 MiB
of RAM in San Jose. The existing persistent volume holds data, checkpoints, and
recommendation exports.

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

Check the Machine state through the Fly dashboard or Machines API after the
idle interval. Requesting the application itself wakes a stopped Machine.
Compute billing stops while the Machine is stopped. Root filesystem, volume,
snapshot, and any other retained resource charges follow Fly's pricing.

## Sources

- [Fly autostop and autostart](https://docs.fly.io/reference/fly-proxy-autostop-autostart)
- [Fly restart policy](https://docs.fly.io/machines/guides-examples/machine-restart-policy)
- [Fly resource pricing](https://docs.fly.io/about/pricing)

Configuration and behavior reviewed on December 3, 2026. Deployment receipts
and live verification establish whether a particular release is active.
