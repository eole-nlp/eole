# Build and maintain the documentation

The website combines these sources:

- `docusaurus_tsx/docs`: handwritten quickstart, concepts, and FAQs.
- `courses/`: tutorials with runnable examples, source links and figures.
- `source`: Sphinx configuration/API references generated from Python objects.
- Repository README, contributing guide, recipes, and `docs/*.md` guides. The
  historical recipe audit and MTP implementation review stay in the repository.

Use a Python environment with Eole's dependencies, Node.js 20 or newer, and
Corepack. Run from the repository root:

```bash
python -m pip install -r docs/requirements.txt
(cd docs/docusaurus_tsx && corepack yarn install --immutable)
bash docs/build_docs.sh
```

The script builds Sphinx Markdown, stages pages in `docs/build/site-docs`, checks
TypeScript, and builds `docs/docusaurus_tsx/build`. It does not publish the site.
For a standalone HTML API reference, run from the repository root:

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m sphinx -E -a -W -b html docs/source docs/build/html
```

Edit the source files, not `build/`, `sphinx_markdown/`, or staged pages. Site
assembly keeps recipe links to other documentation within the site and links
code/config assets to GitHub. Each generated page has an edit link to its real
source. Bibliography and Mermaid nodes are handled by the Sphinx Markdown
translator in `source/conf.py`.
Tracked recipe images are staged beside their Markdown so local screenshots
and animated previews resolve in both GitHub and the documentation website.

The deployment workflow uses the Yarn lockfile. Keep Docusaurus packages aligned
and update the lockfile when changing site dependencies. The generated site
checks broken page links and anchors; this does not prove that external URLs, full training,
or GPU model examples execute successfully.


For dependency maintenance, run `corepack yarn npm audit --all --recursive` in
`docs/docusaurus_tsx`. Audit findings include development/build dependencies and
package deprecation notices, so assess the affected path before claiming runtime
exposure. Docusaurus packages must stay on the same version. The `resolutions`
entries select patched Babel 7, Tinypool, and serialization dependencies; review
whether upstream releases allow these overrides to be removed. After dependency
changes, use `corepack yarn install --immutable` and run the full build above.

## Maintain the courses

The [courses](courses/README.md) live in `docs/courses/`. Add new pages and
figures to Git before building the site. List each lesson under Courses in
`docusaurus_tsx/sidebars.ts`. Link to the source file with a relative path
and name the class or function so readers can find it as the file changes.

The Transformer course doubles as its own test. Use top-level Python fences
for runnable cells and blockquotes for excerpts from Eole. With PyTorch and
Matplotlib installed, run these commands from the repository root.

```bash
python docs/check_courses.py
# To refresh the published plots after editing the course
python docs/check_courses.py --update-figures
```

The check verifies linked `file.py::Class.method` references in both courses.
It runs the cells in a temporary directory, verifies the copy task
and checks that the program produced each referenced plot. Review the
figures and example output together when changing the training code.
