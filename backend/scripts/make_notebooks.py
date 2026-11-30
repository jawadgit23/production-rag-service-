"""Generate the six pipeline notebooks: ``python -m scripts.make_notebooks``."""
import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """import sys, asyncio, os
sys.path.insert(0, os.path.abspath('..'))
from pathlib import Path
from app.config import Settings
CORPUS = Path('../evals/corpus')
settings = Settings()  # PROVIDER=local runs offline; PROVIDER=gemini needs GEMINI_API_KEY
print('provider:', settings.provider)"""

NB = {
"01_document_extraction": [
 ("md", "# 01 · Document extraction\nExtract text from PDF and DOCX, keep page/section metadata, render tables as labelled text."),
 ("code", SETUP),
 ("code", "from app.ingestion.extraction import extract\nfor f in sorted(CORPUS.iterdir())[:4]:\n    r = extract(f, f.suffix)\n    print(f.name, '| pages:', r.page_count, '| sections:', len(r.sections), '| warnings:', r.warnings)\n    print('   ', r.sections[0].text[:120].replace('\\n',' '))"),
 ("md", "## Table handling\nThe DOCX table in `chunking_guide.docx` becomes labelled rows instead of being dropped."),
 ("code", "r = extract(CORPUS/'chunking_guide.docx', '.docx')\nprint(r.sections[-1].section); print(r.sections[-1].text)"),
 ("md", "## Failure cases\nA blank (scanned-like) PDF must be rejected with a clear error."),
 ("code", "import pymupdf\nfrom app.errors import BadRequest\npdf = pymupdf.open(); pdf.new_page(); Path('/tmp/blank.pdf').write_bytes(pdf.tobytes())\ntry: extract(Path('/tmp/blank.pdf'), '.pdf')\nexcept BadRequest as e: print('400 ->', e.message)"),
],
"02_text_chunking": [
 ("md", "# 02 · Text chunking\nCompare chunk configurations on the same document."),
 ("code", SETUP),
 ("code", "from app.ingestion.extraction import extract, Section\nfrom app.ingestion.chunking import chunk_sections, count_tokens\nlong_text = '\\n\\n'.join(\" \".join(f'Sentence {i}-{j} talks about retrieval and chunking.' for j in range(8)) for i in range(20))\nfor size, ov in [(500,75),(700,100),(80,15)]:\n    ch = chunk_sections([Section(long_text, page=1)], size, ov)\n    print(f'size={size} overlap={ov}: {len(ch)} chunks, max tokens={max(c.token_count for c in ch)}')"),
 ("code", "ch = chunk_sections([Section(long_text, page=1)], 80, 15)\nprint('END of chunk 0  :', ch[0].text[-120:]); print('START of chunk 1:', ch[1].text[:120])"),
],
"03_embeddings": [
 ("md", "# 03 · Embeddings\nEmbed texts, check dimensions and that similar texts score higher."),
 ("code", SETUP),
 ("code", "from app.ingestion.embeddings import build_embedder\nemb = build_embedder(settings)\nasync def go():\n    docs = await emb.embed_documents(['The GIL allows one thread at a time.', 'Qdrant is written in Rust.'])\n    q = await emb.embed_query('What does the GIL do?')\n    return docs, q\ndocs, q = await go()\nprint('dimensions:', len(q))\nfor d, name in zip(docs, ['GIL', 'Qdrant']): print(name, round(sum(a*b for a,b in zip(d,q)),3))"),
 ("md", "Both vectors are L2-normalised, so the dot product equals cosine similarity. Documents and queries **must** use the same model."),
],
"04_vector_retrieval": [
 ("md", "# 04 · Vector retrieval\nIndex the corpus in an in-memory Qdrant collection and inspect top-K hits with scores."),
 ("code", SETUP),
 ("code", "from evals.run_evaluation import build_index, USER\nfrom app.ingestion.embeddings import build_embedder\nemb = build_embedder(settings)\nstore, n, secs = await build_index(settings, emb, 700, 100, CORPUS)\nprint(n, 'chunks indexed in', round(secs,2), 's')"),
 ("code", "async def search(q, top_k=5):\n    return await store.search(await emb.embed_query(q), user_id=USER, document_ids=None, top_k=top_k)\nfor q in ['What language is Qdrant written in?', 'Who won the 2022 FIFA World Cup?']:\n    print('\\n', q)\n    for h in await search(q): print(f'  {h.score:.3f}  {h.file_name}  {h.text[:70]!r}')"),
 ("md", "Unanswerable questions score visibly lower: this gap is what the similarity threshold exploits (calibrated in notebook 06)."),
 ("code", "# owner filter: another user sees nothing\nprint(len(await store.search(await emb.embed_query('Qdrant'), user_id='someone-else', document_ids=None, top_k=5)))"),
],
"05_rag_answer_generation": [
 ("md", "# 05 · RAG answer generation\nBuild the grounded prompt, generate, validate citations, refuse when evidence is missing."),
 ("code", SETUP),
 ("code", "from evals.run_evaluation import build_index, USER\nfrom app.ingestion.embeddings import build_embedder\nfrom app.generation import build_llm, build_prompt, generate_answer\nemb, llm = build_embedder(settings), build_llm(settings)\nstore, *_ = await build_index(settings, emb, 700, 100, CORPUS)\nhits = await store.search(await emb.embed_query('What does the GIL do in CPython?'), user_id=USER, document_ids=None, top_k=5)\nprint(build_prompt('What does the GIL do in CPython?', hits[:2])[:700])"),
 ("code", "ans = await generate_answer(llm, 'What does the GIL do in CPython?', hits, [])\nprint(ans.text); print([ (c.source_id, c.file_name, c.score) for c in ans.citations])"),
 ("code", "from app.generation import validate_citations\nprint(validate_citations('Real [S1]. Invented [S99].', hits)[0])  # invented id is stripped"),
],
"06_retrieval_evaluation": [
 ("md", "# 06 · Retrieval evaluation\nHit@K, Recall@K, MRR on the golden set, config comparison and threshold sweep. Same code as `python -m evals.run_evaluation`."),
 ("code", SETUP),
 ("code", "import json\nfrom evals.run_evaluation import evaluate_config, render_markdown\nfrom app.ingestion.embeddings import build_embedder\nfrom app.generation import build_llm\ngolden = json.load(open('../evals/golden_dataset.json', encoding='utf-8'))\nconfigs = json.load(open('../evals/configs.json'))\nemb, llm = build_embedder(settings), build_llm(settings)\nresults = [await evaluate_config(settings, emb, llm, c, golden, CORPUS, True, False) for c in configs]\nprint(render_markdown(settings.provider, results, settings)[:2500])"),
],
}
for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, OUT / f"{name}.ipynb")
print("notebooks written")
