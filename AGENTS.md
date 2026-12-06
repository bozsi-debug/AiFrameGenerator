# Project instructions

- Keep work in this project folder. Use English for source, filenames, commits and documentation. Give concise progress and results in Hungarian.
- Plan complex work with the strongest available reasoning. Delegate independent subtasks to the least expensive suitable model when delegation is available. If the task is too large for one run, finish and document the current stable milestone, then stop.
- Use free components and pin downloads to upstream releases. Document the source, license and prerequisites for each component. Verify RTX 2080 SUPER and SM 7.5 support for any CUDA or TensorRT package before installing it.
- Test features on the actual player and machine before surfacing them in the interface. Use real MPV or driver readings for telemetry and identify unavailable values. Keep normal playback usable when AI is disabled.
- Keep runtime downloads, caches and configuration portable. Leave machine-wide configuration, startup registration, services, scheduled tasks and other projects untouched.
- Put player, setup helpers and future worker processes in the application-owned Job Object before resuming them. Verify close and forced-exit cleanup without stopping unrelated processes.
- Preserve the Jellyfin server as configured. Store future credentials securely and keep them out of source, Git, process arguments and diagnostic output.
- Rebuild and smoke-test each working milestone. Commit to local Git and keep the repository private. Keep downloads, executables, media, caches and user data out of Git.
