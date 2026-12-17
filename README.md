# Boyuan Zhang — Academic website v2.4

Responsive academic website for GitHub Pages. The four main pages are Home, Research, CV, and Personal. The former /misc/ URL redirects to /personal/, and /about/ and /about.html redirect to Home.

## Updating the new site
- `_data/profile.yml`: profile metadata, links, and CV date. Edit `index.html` for the biography.
- `_data/publications.yml`: publication list; set `featured: true` for homepage selections. The optional `figures` list supports path, alt and caption. BibTeX is provisional pending final proceedings metadata.
- `_data/research.yml`, `_data/previous.yml`, `_data/personal.yml`: research topics, past projects, photographs and map.
- `files/CV.pdf`: replace with the latest CV and update `cv_updated` in `_data/profile.yml`. The CV page adds a build-specific cache-busting query parameter. `files/archive/CV-2026-08.pdf` preserves the August 2026 CV.
- `assets/css/v2.css`: new design system, responsive layout and dark mode. The shared layout and header/footer render the current site.

## Local build
Run `bundle install` and `bundle exec jekyll serve`, or `bundle exec jekyll build` to generate _site. The site uses a minimal Jekyll configuration and retains only the four primary pages, compatibility redirects, and a 404 page. Historical AcademicPages source, academic records, and unused personal photographs are preserved on the public `archive/academicpages` branch. The original active images and the archived August 2026 CV are preserved.

The new site uses EB Garamond for the English name, system Kaiti fallbacks for the Chinese name, Source Serif 4 headings and Source Sans 3 body text. The 4:5 portrait uses CSS cropping. The two C2G figures are taken from the revised manuscript and November 2026 lab presentation respectively.

## Compatibility and analytics
- /about/ and /about.html redirect to Home; /misc/ redirects to Personal.
- /projects/ and /portfolio/ redirect to /research/#previous. Other retired pages return 404.
- GA4 uses the existing measurement ID in `_config.yml` and `_includes/analytics.html`, included by `_layouts/v2.html` only when `JEKYLL_ENV=production`. Local development does not load the tag by default.
- To test a production build locally: `JEKYLL_ENV=production bundle exec jekyll build`. Inspect generated HTML for one GA4 initialization per main page. Verify actual events in GA4 Realtime after deployment.
