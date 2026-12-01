# Design system

## Direction

The interface is an operating workspace for used-car buyers, styled like a concise inspection dossier. The visual system prioritizes scanability, clear evidence, and familiar controls over decorative dashboard patterns.

## Palette

- **Paper:** `#f2f4ef` page background and `#ffffff` content surfaces.
- **Graphite:** `#202820` primary text and navigation rail.
- **Muted ink:** `#59645b` supporting text.
- **Inspection lime:** `#c4df62` selected navigation and primary actions.
- **Semantic states:** muted green for positive results, amber for warnings, red for high-risk findings, and neutral green-grey for informational states.

## Typography and shape

Use the system UI sans-serif stack for all labels, controls, and prose. Headings are compact and semibold; labels use restrained uppercase tracking. Square 4px corners and thin graphite or mineral-grey rules establish report structure. Keep shadows minimal and controls consistent across pages.

## Components and behavior

- The dark side rail is the persistent page index; the active route uses inspection lime.
- Dashboard mastheads pair the buyer-focused headline with a compact brand plate.
- Metrics, tables, risk flags, forms, and expanders share white surfaces and quiet borders.
- Primary actions and selected navigation use inspection lime; red and amber remain reserved for risk states.
- Plotly charts use graphite and muted green tones.
- The saved-car shortlist uses native Streamlit forms and tables for listing entry and side-by-side comparison, with explicit session lifetime and unverified-data messaging.
- At tablet widths, reduce page padding and masthead scale. At 640px and below, stack the masthead and metrics for a narrow viewport.
- Preserve visible keyboard focus and respect reduced-motion preferences.

## Implementation

The app remains a Python/Streamlit application. Custom CSS and small HTML fragments are rendered through Streamlit; no separate Tailwind or JavaScript frontend is required.
