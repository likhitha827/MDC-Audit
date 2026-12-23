# Reproduce the sample audits

Use the free CC0-1.0 **Common Voice Scripted Speech 28.0** archives from Mozilla
Data Collective. These are small, illustrative audits, not quality estimates
for an entire language or the full Common Voice release.

| Locale | Mozilla Data Collective datasheet |
| --- | --- |
| `ht` | [Haitian](https://mozilladatacollective.com/datasets/cmxnuaedh005v07o08do434xo) |
| `ve` | [Tshivenda](https://mozilladatacollective.com/datasets/cmxnub9cr005z07o05s02c33b) |
| `xh` | [Xhosa](https://mozilladatacollective.com/datasets/cmxnu9jd1005q07o0k9xqye4s) |

Download and unpack the archives locally under the source terms. Do not commit
audio, metadata, or speaker identifiers. Install the project per the root
README and run the following with the corresponding locale directories:

```sh
python examples/reports/generate.py /path/to/ht ht examples/reports/ht.md
python examples/reports/generate.py /path/to/ve ve examples/reports/ve.md
python examples/reports/generate.py /path/to/xh xh examples/reports/xh.md
```

The script selects the first 20 unique validated MP3 filenames in lexical order
(or all if fewer than 20 are present), then passes that metadata and only those
matching files to the installed `mdc-audit` command.

### Archive verification

Compare the SHA-256 digest of each download with the archive checksum listed
for its dataset on Mozilla Data Collective.

| Locale | Archive SHA-256 |
| --- | --- |
| `ht` | `716935a049bc92aa8f7ebb698100442da9e886beffbd492856f77ff4755953d7` |
| `ve` | `f2439e19c8cdf71066a21d74ae6885e1e652188d4d6f780b1f76158349a399a6` |
| `xh` | `586edb138ad57ee3119bffb1981f0ecb21f71343200372eff4046735cadebf57` |
