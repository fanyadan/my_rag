from pathlib import Path
import unittest

import agent_self_ingest
import ragdb


class ChunkTextTests(unittest.TestCase):
    def test_chunk_text_keeps_short_text_single_chunk(self) -> None:
        self.assertEqual(
            ragdb.chunk_text("abcdefghij", chunk_size=10, overlap=3),
            ["abcdefghij"],
        )

    def test_chunk_text_keeps_chunks_within_size(self) -> None:
        text = "\n".join(f"+\tline_{index} = value_{index};" for index in range(80))

        chunks = ragdb.chunk_text(text, chunk_size=120, overlap=25)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))

    def test_chunk_text_avoids_known_mid_token_patch_boundaries(self) -> None:
        text = Path(
            "sample_docs/0001-tcp-fix-TCP-AO-verification-bypass-in-TIME-WAIT-stat.patch"
        ).read_text(encoding="utf-8")

        chunks = ragdb.chunk_text(text, chunk_size=1200, overlap=200)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1200 for chunk in chunks))
        self.assertFalse(
            any(
                chunk.startswith(("cp_ao_verify_hash_timewait", "f (ao_info)"))
                for chunk in chunks
            )
        )


class IngestDefaultsTests(unittest.TestCase):
    def test_ragdb_ingest_includes_patch_files_by_default(self) -> None:
        parser = ragdb.build_parser()
        args = parser.parse_args(["ingest", "sample_docs"])

        self.assertIn(".patch", args.ext)
        self.assertIn(".diff", args.ext)

    def test_agent_self_ingest_includes_patch_files_by_default(self) -> None:
        parser = agent_self_ingest.build_parser()
        args = parser.parse_args(["--domain", "main"])

        self.assertIn(".patch", args.ext)
        self.assertIn(".diff", args.ext)


if __name__ == "__main__":
    unittest.main()
