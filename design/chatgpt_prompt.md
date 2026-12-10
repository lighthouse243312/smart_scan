You are a senior mobile product designer. Redesign the UI of my iOS/Android app "Smart Scan" so it looks polished, modern and trustworthy, at the level of top App Store utility apps (Apple Notes scanner, Adobe Scan, Genius Scan), but with its own identity. The app is built in Flutter (Material 3), so the design must be buildable with standard Flutter widgets.

## What the app does
Smart Scan turns photos of paper documents into clean digital copies:
- Scan with the camera (edges found and cropped automatically), pick photos from the library, or import a PDF.
- Sharpen the pages and remove shadows.
- Its signature feature: erase handwriting from printed pages (a filled-in worksheet becomes a blank copy again). It shows the detected handwriting as a red overlay; yellow marks print that was written over and will be rebuilt. The user can adjust a sensitivity slider and correct the result with a brush ("Mark to erase" / "Keep").
- Export to PDF, Word (.docx) or PNG images; share, or save to Photos.
- All processing is on-device; no login needed (the user is a "Guest", sign-in is "coming soon").
Users: students, parents, teachers, office workers, mainly in Vietnam. UI languages: Vietnamese, English, French, Japanese, Korean, Chinese, so layouts must tolerate long Vietnamese/French labels.

## Current screens (keep this structure and flow)
Bottom tabs: Scan · Documents · Account.
1. Home / Scan tab: headline "Tidy documents, ready to share", three big actions (Scan document, Pick from library, Import a PDF), a "Recent" row of documents with "See all", and a language button.
2. Step flow with a 4-step progress indicator: Capture → Process → Handwriting → Export.
3. Process ("Sharpen & clean"): large page preview, Original/Processed toggle, page strip of thumbnails ("Page 2/5"), rotate left/right, delete page, add more pages (scan / library / PDF), buttons "Erase writing" and "Export now".
4. Handwriting: page preview with red/yellow overlay, show/hide detected area, method (Ink colour / Ink colour + AI), sensitivity slider, brush modes (View / Mark to erase / Keep), "Erase all pages", "Skip", progress text "Finding handwriting… page 2 of 5", hint text.
5. Export: file name field, format cards (PDF / Word / PNG with one-line descriptions), "Share PDF", "Save images", "Save to documents", "New document".
6. Documents tab: grid/list of saved documents (thumbnail, name, page count), empty state, detail screen with Edit again / Share / Rename / Delete.
7. Account tab: Guest card with "Sign in (coming soon)", Settings, Language, Storage ("12 documents on this device"), About / Version.

## Current style (you may evolve it)
Calm and soft: sage teal primary #5B8A84, dusty peach accent #E3A68C, warm ivory background #F8F6F2, ink text #2F3B3A, muted #7D8886, 16px rounded cards, flat (no shadows). It feels a bit plain; make it more premium and distinctive without becoming noisy.

## What I want from you
1. A short design direction: mood, 2 alternative directions, and the one you recommend and why.
2. A full design system: colour tokens (light AND dark mode, with hex), typography scale (font family available on Google Fonts that supports Vietnamese diacritics), spacing scale, corner radii, elevation/shadow, icon style, button/card/chip/slider/bottom-sheet/snackbar styles, and the colours for the red erase overlay and yellow rebuild overlay that stay readable on both white paper and dark mode.
3. Screen-by-screen layout for every screen above (and the empty, loading, error and permission-denied states): component hierarchy, sizes, spacing, what is primary vs secondary action, and microcopy improvements in English and Vietnamese.
4. A high-fidelity mockup image for the 5 key screens: Home, Process, Handwriting, Export, Documents (iPhone 15 size, light mode), plus Home in dark mode.
5. An app icon concept and the App Store screenshot set (6 screenshots with short headline captions) that sells the "erase handwriting" feature with before/after.
6. A Flutter `ThemeData` (Material 3) implementing the light and dark themes, ready to paste into `lib/core/theme/app_theme.dart`, keeping the class names `AppColors` and `AppTheme` (`AppTheme.light`, add `AppTheme.dark`).

Constraints: accessible contrast (WCAG AA), touch targets at least 44pt, one-handed use (primary actions in the lower half), works on small phones (iPhone SE) and tablets, no features that the app does not have (no login flow, no payments, no cloud sync yet).
