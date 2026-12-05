# Boyuan Zhang — Academic website v2.4

Responsive academic website for GitHub Pages. The four main pages are Home, Research, CV, and Personal. The former /misc/ URL redirects to /personal/, and /about/ and /about.html redirect to Home.

## Updating the new site
- `_data/profile.yml`: profile metadata, links, and CV date. Edit `index.html` for the biography.
- `_data/publications.yml`: publication list; set `featured: true` for homepage selections. The optional `figures` list supports path, alt and caption. BibTeX is provisional pending final proceedings metadata.
- `_data/research.yml`, `_data/previous.yml`, `_data/personal.yml`: research topics, past projects, photographs and map.
- `files/CV.pdf`: update when ready; `files/archive/CV-2026-08.pdf` preserves the existing PDF.
- `assets/css/v2.css`: new design system, responsive layout and dark mode. The new layout and header/footer have v2-specific names to avoid collisions with legacy AcademicPages routes.

## Local build
Run `bundle install` and `bundle exec jekyll serve`, or `bundle exec jekyll build` to generate _site. Existing GitHub Pages configuration and legacy content remain in place to preserve prior URLs. The four primary pages use the new layout; legacy pages retain their original templates. The original images and downloadable files are unchanged.

The new site uses EB Garamond for the English name, system Kaiti fallbacks for the Chinese name, Source Serif 4 headings and Source Sans 3 body text. The 4:5 portrait uses CSS cropping. The two C2G figures are taken from the revised manuscript and November 2026 lab presentation respectively.
