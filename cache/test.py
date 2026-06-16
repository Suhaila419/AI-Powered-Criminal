from verification import verify_answer, apply_verification_policy

def test_supported_article():
    answer = "وفقًا للمادة 234 يعاقب الجاني بالسجن."
    articles = [{"law_name": "قانون العقوبات", "article_number": "234", "text": "المادة 234 ..."}]
    report = verify_answer(answer, articles)
    assert report["is_fully_supported"]

def test_unsupported_article():
    answer = "وفقًا للمادة 999 يعاقب الجاني بالغرامة."
    articles = [{"law_name": "قانون العقوبات", "article_number": "234", "text": "المادة 234 ..."}]
    report = verify_answer(answer, articles)
    assert not report["is_fully_supported"]
    assert "999" in report["unsupported_articles"]

def test_policy_warn():
    answer = "المادة 999 تنص على ..."
    articles = [{"law_name": "x", "article_number": "234", "text": "..."}]
    report = verify_answer(answer, articles)
    out = apply_verification_policy(answer, report, policy="warn")
    assert "⚠️" in out
    
    