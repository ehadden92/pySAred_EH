# Security policy for pySAred_EH

The 2.0.0 candidate is under evaluation. No public support end date or institutional maintenance agreement is established by this build.

## Confidential reporting

Use **Security → Report a vulnerability** on the [public repository](https://github.com/ehadden92/pySAred_EH/security) when available. Otherwise use an established private channel to the maintainer, Dr. Elhoucine Hadden. For a managed installation follow the facility's incident procedure as well. If a confidential channel is unavailable, request one without revealing technical details. Never post private data to a public issue.

Provide the version, platform, impact and minimal synthetic reproduction. Exclude real experiment data, credentials, private paths and identifying logs. A checksum identifies a file but does not establish its author.

## Safe operation

Use the approved distribution as an ordinary user. Verify integrity against a separate trusted record. Keep the executable away from shared input directories. Open only authorised regular files. HDF5 native parsing occurs before some application checks. Use isolation and resource limits for externally acquired data. External storage and external native filters are unsupported. Avoid shared writable output directories. Existing output names can be replaced. Keep backups. Review names, hashes, comments, experiment identifiers and sample metadata before sharing exports.

Use a current supported operating system and runtime. Install verified updates from the maintainer or facility administrator. No updater or telemetry service is required. Remove the executable and user-created working files according to site retention rules. Do not remove shared system runtimes.

## Component controls

- Both target builds omit Pillow ImageMath because of [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). Recheck the environment after every update. The Linux installer derives a local wheel from the verified Pillow 13.0.0 wheel and preserves its licence. Do not redistribute that local wheel as an upstream build.
- The portable binary uses OpenSSL 3.5.10 for CPython. It excludes the optional Qt OpenSSL backend and unpinned host libraries. The build host and Linux OS need their own security updates.
- QtGui uses Qt 6.12.1 with both vendor fixes for [CVE-2026-124632](https://www.qt.io/blog/security-advisory-cve-2026-124632-qt). The upstream version string is unchanged. Check the loaded library hash against qtfix/qt-hashes.json. Stock 6.12.1 lacks the fixes. Keep fonts and plugins under trusted control.
