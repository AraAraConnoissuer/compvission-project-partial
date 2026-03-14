# Annotation Settings (Overhead Parking Footage)

Use these exact rules for consistent labels and better training quality.

## Tool Setup
- Format: YOLO (txt)
- Single class only: `vehicle` (class id `0`)
- Draw rectangular boxes tightly around each vehicle body

## Label What
- All cars, SUVs, vans, pickups, and trucks in parking slots or lanes
- Partially occluded vehicles if at least about 20% of the body is visible

## Do Not Label
- Shadows
- Parking lines, arrows, slot numbers
- Cones, people, motorcycles (unless you decide to include them as vehicle too)
- Watermarks/text overlays

## Box Rules
- Keep boxes tight to visible vehicle body, not the shadow
- If a vehicle is cut off by image border, box only the visible portion
- Do not merge two vehicles into one box

## Sampling Guidance
- Include day/night or bright/dim if available
- Include crowded and sparse sections
- Include frames with glare, shadows, and partial occlusions

## Quality Checklist
- Every visible vehicle should have one box
- No false boxes on background patterns
- Class id in every label line should be `0`
- Label filename must exactly match image filename stem

## Recommended Split
- Train: 80%
- Val: 20%

## Suggested Starting Dataset Size
- Minimum: 300 images
- Better: 500-1000 images
