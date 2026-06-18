from retrieval.content_parser import ContentParser


def test_content_parser_extracts_body_and_removes_script_style():
    html = """
    <html>
      <head>
        <title>Parser Test</title>
        <script>secret_script()</script>
        <style>.hidden { display: none; }</style>
      </head>
      <body>
        <nav>Navigation noise</nav>
        <main>
          <h1>Important Title</h1>
          <p>Useful paragraph about evidence extraction.</p>
          <ul><li>Useful list item.</li></ul>
        </main>
      </body>
    </html>
    """

    parsed = ContentParser(chunk_chars=400, max_chunks=3).parse(html, url="https://example.com")

    assert "Useful paragraph" in parsed.text
    assert "Useful list item" in parsed.text
    assert "secret_script" not in parsed.text
    assert "display: none" not in parsed.text
    assert parsed.chunks
