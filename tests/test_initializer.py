"""Tests for graph initialization logic."""

import tempfile
import os
import unittest

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.storage import GraphStorage
from src.initializer import GraphInitializer


class TestMarkdownParsing(unittest.TestCase):
    """Tests for markdown parsing."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)
        self.initializer = GraphInitializer(self.storage)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_preamble_content_preserved(self):
        """Content before the first heading should be preserved."""
        markdown = """This is preamble content that comes before any heading.
It should not be lost!

# First Heading

Content under first heading.
"""
        count = self.initializer.initialize_from_markdown(markdown, "test")

        # Should have 2 nodes: preamble + first heading
        self.assertEqual(count, 2)

        # Check that preamble content exists in the graph
        nodes = list(self.storage.get_all_nodes())
        contents = [n.content for n in nodes]

        # Preamble content should be present
        preamble_found = any("preamble content" in c.lower() for c in contents)
        self.assertTrue(preamble_found, f"Preamble content not found. Contents: {contents}")

    def test_no_preamble_works(self):
        """Markdown starting with heading should work normally."""
        markdown = """# First Heading

Content under first heading.

## Second Heading

Content under second heading.
"""
        count = self.initializer.initialize_from_markdown(markdown, "test")

        # Should have 2 nodes (the two headings with content)
        self.assertEqual(count, 2)

    def test_only_preamble(self):
        """Document with no headings should create single section."""
        markdown = """Just some plain text without any headings.
Multiple lines here.
"""
        count = self.initializer.initialize_from_markdown(markdown, "test")

        # Should create a single "Document" section (as fallback)
        self.assertEqual(count, 1)


class TestTextChunking(unittest.TestCase):
    """Tests for text chunking."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)
        self.initializer = GraphInitializer(self.storage)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_overlap_equals_chunk_size_no_infinite_loop(self):
        """Chunking with overlap >= chunk_size should not cause infinite loop."""
        # This test would hang forever if the bug exists
        text = "A" * 100
        # overlap equals chunk_size - was causing infinite loop
        chunks = self.initializer._chunk_text(text, chunk_size=10, overlap=10)

        # Should complete and produce chunks
        self.assertGreater(len(chunks), 0)
        # All text should be covered
        self.assertTrue(all(len(c) > 0 for c in chunks))

    def test_overlap_greater_than_chunk_size(self):
        """Overlap greater than chunk_size should be safely handled."""
        text = "A" * 100
        chunks = self.initializer._chunk_text(text, chunk_size=10, overlap=20)

        self.assertGreater(len(chunks), 0)

    def test_zero_chunk_size(self):
        """Zero chunk_size should use safe default."""
        text = "A" * 100
        # Should not crash or infinite loop
        chunks = self.initializer._chunk_text(text, chunk_size=0, overlap=10)
        self.assertGreater(len(chunks), 0)

    def test_negative_overlap(self):
        """Negative overlap should be treated as zero."""
        text = "A" * 100
        chunks = self.initializer._chunk_text(text, chunk_size=20, overlap=-5)
        self.assertGreater(len(chunks), 0)

    def test_normal_chunking(self):
        """Normal chunking should work correctly."""
        text = "The quick brown fox jumps over the lazy dog. " * 10
        chunks = self.initializer._chunk_text(text, chunk_size=50, overlap=10)

        # Should have multiple chunks
        self.assertGreater(len(chunks), 1)

        # Chunks should overlap (at least some content appears in multiple chunks)
        # Just verify we get reasonable output
        total_chars = sum(len(c) for c in chunks)
        # With overlap, total should be more than original
        self.assertGreaterEqual(total_chars, len(text.strip()))


class TestInputValidation(unittest.TestCase):
    """Tests for input validation in server handlers."""

    def test_import_server_module(self):
        """Server module should import without errors (skipped if mcp not installed)."""
        try:
            import mcp
        except ImportError:
            self.skipTest("mcp module not installed - skipping server import test")

        from src import server
        # Basic sanity - server exists and has the handlers
        self.assertTrue(hasattr(server, 'handle_query'))
        self.assertTrue(hasattr(server, 'handle_persist'))
        self.assertTrue(hasattr(server, 'handle_initialize'))
        self.assertTrue(hasattr(server, 'handle_maintain'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
