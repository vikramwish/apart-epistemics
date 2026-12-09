# Study 4 deviations and operational record

Pre-collection status: no Study 4 model calls. Evidence plus recall and a 0.02 Brier
target were explicitly approved before registration. The 216-task sample, m=15
evidence family, secondary recall family and fixed 138,240-cell grid are specified
before any Study 4 outcomes. These are design decisions, not post-data deviations.

Live collection remains gated on the preregistration commit. Record any later
technical interruption, model change, missingness event requiring adjudication or
analysis departure here, with timestamps. Do not overwrite original raw logs.

## Launch

The user approved the verified opaque response-ID scan exception with “run”.
The preregistration commit is fb97cdc9ec15fc2cfa570e377de2e13928f99e9b (2026-11-17 06:29:12 UTC).
Collection was launched at 2026-11-17T06:30:00.961974+00:00. The original logs were not edited.

First recorded API start: 2026-11-17T06:30:01.896197+00:00, after the local
registration commit at 06:29:12 UTC. Initial responses from all four registered
models were saved. Payload checks confirm the UTC date, no temperature/top_p and
reasoning none where supported. HTTP 429 events are retained under the existing
retry policy; their charges remain unknown rather than assumed free.

Remote publication attempt: normal GitHub DNS failed. A process-local Git DNS
override (TLS verification retained) reached GitHub, but pushing was blocked by
missing usable GitHub credentials. The registration is committed locally and is
not yet publicly pushed. This operational limitation does not alter collection.

## Operational check on 18 November 2026

At 05:44 UTC, 35,274 of 138,240 cells were saved (55 complete tasks), with two
persistent parse misses. Collection remained live at the registered four-worker
fallback. HTTP 429 and 502 errors remained under the existing retry policy.
Mac power logs confirm sleep interruptions; the original keep-awake helper was
no longer running. An idle-sleep guard was restored at 2026-11-18T05:44:58.511572+00:00
without changing model settings, sample, retry policy, or analysis. No treatment
effects were inspected. Keeping the lid open and power connected remains necessary
for uninterrupted local collection.

Correction to the immediately preceding operational note: the sleep-guard
restoration was attempted but failed. Direct verification returned "Failed to
create PreventUserIdleSystemSleep assertion"; pmset reported no assertions.
The collection process remains running. No global power settings were changed.
