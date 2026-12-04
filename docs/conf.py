"""Sphinx configuration for the StePy GitHub Pages site."""

project = "StePy"
author = "Ian L. Morgan"
copyright = "2026, Ian L. Morgan"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

html_theme = "furo"
html_title = "StePy documentation"
html_baseurl = "https://ianlmorgan.github.io/StePy/"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/ianlmorgan/StePy/",
    "source_branch": "main",
    "source_directory": "docs/",
}
