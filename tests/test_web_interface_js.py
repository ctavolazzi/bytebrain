import unittest
import json
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import shutil
import re

# Import the web app
from model_comparator.web.app import app

class TestWebInterfaceJS(unittest.TestCase):
    """Test cases for JavaScript functionality in the web interface."""

    def setUp(self):
        """Set up test environment before each test."""
        # Create a temporary directory for test files
        self.temp_dir = tempfile.TemporaryDirectory()

        # Set the Flask app to testing mode
        app.testing = True

        # Create the Flask test client
        self.app = app.test_client()

        # Patch the RESULTS_DIR configuration
        self.patcher = patch('model_comparator.web.app.RESULTS_DIR', Path(self.temp_dir.name) / "results")
        self.patcher.start()

    def tearDown(self):
        """Clean up after each test."""
        self.patcher.stop()
        self.temp_dir.cleanup()

    def test_static_css_file_exists(self):
        """Test that the CSS file is accessible."""
        # Flask's test client will automatically find static files
        # as long as they're in the right directory
        response = self.app.get('/static/css/styles.css')

        self.assertEqual(response.status_code, 200)
        self.assertIn('text/css', response.content_type)

    def test_static_js_file_exists(self):
        """Test that the JavaScript file is accessible."""
        response = self.app.get('/static/js/main.js')

        self.assertEqual(response.status_code, 200)
        self.assertIn('javascript', response.content_type.lower())

    def test_index_includes_js_css_links(self):
        """Test that the index page includes links to JavaScript and CSS files."""
        response = self.app.get('/')

        self.assertEqual(response.status_code, 200)

        # Now these links should exist in our template
        self.assertIn(b'<link rel="stylesheet" href="/static/css/styles.css">', response.data)
        self.assertIn(b'<script src="/static/js/main.js"></script>', response.data)

    def test_form_structure(self):
        """Test that the comparison form has the expected structure for JS interaction."""
        response = self.app.get('/')

        self.assertEqual(response.status_code, 200)

        # These assertions should pass even with our minimal implementation
        self.assertIn(b'<form id="comparison-form">', response.data)
        self.assertIn(b'<textarea id="topic"', response.data)
        self.assertIn(b'<div id="models-container">', response.data)
        self.assertIn(b'<button type="button" id="add-model">', response.data)

    def test_comparison_page_structure(self):
        """Test that the comparison page has the expected structure for JS interaction."""
        response = self.app.get('/comparison/test-id')

        self.assertEqual(response.status_code, 200)

        # Look for the prompt text element
        self.assertIn(b'<p id="prompt-text">', response.data)

        # Using regular expressions for more flexible matching
        self.assertTrue(re.search(rb'<div\s+id="metrics-chart"', response.data))
        self.assertTrue(re.search(rb'<div\s+id="metrics-table"', response.data))
        self.assertTrue(re.search(rb'<div\s+id="responses-container"', response.data))

    def test_error_page(self):
        """Test that the error page renders correctly."""
        # We're testing a route that doesn't exist to trigger a 404
        response = self.app.get('/this-does-not-exist')

        self.assertEqual(response.status_code, 404)
        self.assertIn(b'Error 404', response.data)
        self.assertIn(b'Page not found', response.data)

if __name__ == '__main__':
    unittest.main()