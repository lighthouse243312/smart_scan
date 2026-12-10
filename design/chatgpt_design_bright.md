# Smart Scan 2.0 — "Electric Blue" (ChatGPT design, 2026-12-04)

Source: ChatGPT conversation "Redesign Smart Scan UI", after asking for brighter colours.
Board image: `chatgpt_board_bright.jpg`.

Concept: "Scan. Clean. Reuse." Bright, energetic, professional. Balance about 70% white/neutral,
20% blue/pale blue, 10% accent. Editing screens stay restrained so the page is the focus.

## Brand colours
| Name | Hex |
|---|---|
| Electric Blue (primary) | #2457F5 |
| Deep Cobalt | #173CCB |
| Sky Blue | #36C5F0 |
| Fresh Lime (signature accent, always dark text on it) | #C5F36A |
| Ice Blue | #EDF3FF |
| Pure White | #FFFFFF |

## Tokens
| Token | Light | Dark |
|---|---|---|
| Primary | #2457F5 | #A4BAFF |
| On primary | #FFFFFF | #10265F |
| Primary container | #E5EDFF | #203A78 |
| On primary container | #173CCB | #DCE6FF |
| Secondary | #5267A3 | #B7C7F2 |
| On secondary | #FFFFFF | #172B56 |
| Secondary container | #E8EDFF | #2C3D64 |
| On secondary container | #263B78 | #DFE7FF |
| Accent | #C5F36A | #C5F36A |
| On accent | #172B08 | #172B08 |
| Background | #F6F8FC | #0C1220 |
| Surface | #FFFFFF | #151F32 |
| Surface raised | #EDF3FF | #1D2A40 |
| Text primary | #17233D | #F1F5FF |
| Text secondary | #52617A | #A8B6CF |
| Text muted | #62718A | #94A4BF |
| Border | #DFE5EF | #2B3A54 |
| Control outline | #78869E | #8293B0 |
| Success | #087A45 | #65E6A3 |
| Warning | #8A5700 | #FFD166 |
| Error | #C6283D | #FFB3BA |
| On error | #FFFFFF | #650019 |

## Handwriting overlays (same in both themes, page stays white in dark mode)
- Erase: #FF3B55 at 26% opacity, dashed outline #C6283D
- Restore print: #FFCF33 at 38% opacity, solid outline #8A5700

## Typography — Be Vietnam Pro (400/500/600/700); CJK falls back to Noto Sans JP/KR/SC
| Style | Size / line height | Weight |
|---|---|---|
| Marketing display | 36 / 44 | 700 |
| Home headline | 28 / 36 | 700 |
| Screen title | 24 / 32 | 700 |
| Section heading | 20 / 28 | 600 |
| Card title | 16 / 24 | 600 |
| Body large | 16 / 24 | 400 |
| Body medium | 14 / 22 | 400 |
| Button | 14 / 20 | 600 |
| Caption | 12 / 18 | 400 |
| Navigation label | 12 / 16 | 600 |

## Spacing, radii, elevation
- 4dp grid: 4, 8, 12, 16, 20, 24, 32, 40, 48, 64.
- Screen margin 20dp (16 on compact phones, 32 on tablets); card padding 16; section gap 24; icon-to-text 12.
- Radii: chip 10, input 14, button 16, card 20, hero 24, bottom sheet 28. Touch target min 48x48.
- Flat surfaces: no shadow. Cards: 1dp border. Hero/preview: #17233D 8%, blur 20, y 6.
  Floating controls: #2457F5 16%, blur 20, y 6. Bottom sheets: #0C1220 16%, blur 32, y -8.

## Screens (from the board)
Home: bold blue hero card ("Tài liệu gọn gàng, sẵn sàng chia sẻ") with illustration, then
Scan document (filled blue), Pick from library, Import PDF as feature rows with colourful icons,
"Recent" list. Step screens keep a 4-dot stepper at the top, primary action bottom-right.
App icon: white document with blue scan corners and a lime sparkle on an electric-blue tile.
App Store set: "Erase handwriting. Reuse any worksheet." · "Smart detection. Precise results." ·
"Scan paper. Capture every detail." · "Sharper pages. Fewer shadows." · "Export your way. PDF,
Word or PNG." · "Your documents. Your device."
