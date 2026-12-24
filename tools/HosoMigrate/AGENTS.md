# HosoMigrate

Migration scripts for `.hosohoso` files and server configs.

- `hosohoso_v1_to_v2.py` upgrades pack files; `config_v1_to_v2.py` upgrades
  server configs. Both only read the old file.
- Keep conversions byte-exact for model sections and update the changelog in
  `docs/hosohoso-file-changelog.md` on format changes.
- Unit tests live beside the scripts.
