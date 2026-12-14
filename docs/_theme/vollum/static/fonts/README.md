# Fonts for the documentation site

Unmodified web fonts, served from the site itself so no page calls a font service.

| File | Typeface | Source |
| --- | --- | --- |
| `SourceSerif4-Regular.woff2`, `-It`, `-Semibold` | Source Serif 4, text optical size | Adobe's release 4.005 (`source-serif` 4.5.1 on npm), `WOFF2/OTF` |
| `SourceSerif4Subhead-Semibold.woff2`, `-It` | Source Serif 4, subhead optical size, for headlines | the same release |
| `IBMPlexSans-Regular.woff2`, `-Medium`, `-SemiBold`, `-Italic` | IBM Plex Sans | IBM's release (`@ibm/plex-sans` 2.0.0 on npm), `fonts/complete/woff2` |
| `IBMPlexMono-Regular.woff2`, `-Italic` | IBM Plex Mono | IBM's release (`@ibm/plex-mono` 2.5.0 on npm), `fonts/complete/woff2` |

Adobe's Source Serif files carry PostScript hints, so they stay crisp on
standard-resolution Windows screens; Plex carries TrueType hints. The files are
not subset or renamed: both families have Reserved Font Names, so a modified
copy would need a new name. Both are under the SIL Open Font License 1.1; the
licences are in this folder.
