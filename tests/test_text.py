from groundtruth.text import content_tokens, ngrams, numbers, raw_tokens, sentences, stem


def test_stopwords_dropped_but_content_kept():
    tokens = content_tokens("Built a service with PostgreSQL and Redis")
    assert "postgresql" in tokens
    assert "redis" in tokens
    assert "the" not in tokens
    assert "with" not in tokens


def test_urls_are_stripped_before_tokenising():
    tokens = content_tokens("See https://github.com/Ayush1015/Trust-Guard for details")
    assert "https" not in tokens
    assert "github.com" not in tokens
    assert "detail" in tokens  # stemmed


def test_http_as_a_word_survives():
    assert "http" in content_tokens("Includes unit, SQL and HTTP tests")


def test_plural_and_gerund_collapse():
    assert stem("pipelines") == stem("pipeline")
    assert stem("testing") == stem("test")
    assert stem("built") == "built"


def test_numbers_are_normalised():
    assert numbers("Cut latency to 1.37 ms at 10,000 partners") == ["1.37", "10000"]


def test_raw_tokens_keep_technical_forms():
    toks = raw_tokens("C++17 with FastAPI and Node.js")
    assert "C++17" in toks
    assert "FastAPI" in toks
    assert "Node.js" in toks


def test_sentences_split_on_blank_lines_and_periods():
    assert sentences("One thing. Two things.\n\nThird.") == ["One thing.", "Two things.", "Third."]


def test_ngrams():
    assert ("a", "b") in ngrams(["a", "b", "c"], 2)
    assert ngrams(["a"], 3) == set()
