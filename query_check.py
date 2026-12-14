import itertools
import math
import pathlib
import re

import ngram
import trees


def getPossibleTerms(documents):
	forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
						 'that']
	forbiddenStartEnd = [r'\w{1,3}',  # stop words
						 ]

	exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	ngrams = list()
	for n in range(1, 5):
		for g in ngram.generateNGrams(documents, n):
			t = ' '.join(g)
			if re.search(exp1, t) or re.search(exp2, t):
				continue

			ngrams.append(t)
	return ngrams


if __name__ == '__main__':
	corpusImplicit = ngram.loadDocuments(pathlib.Path(r'D:\systematic-mapping\corpora\Not contain Puzzle'))
	corpusExplicit = ngram.loadDocuments(pathlib.Path(r'D:\systematic-mapping\corpora\Contain Puzzle'))
	corpusNegative = ngram.loadDocuments(pathlib.Path(r'B:\not in scope'))

	forbiddenTerms = ['1',
					  'reason', 'reasoning']
	terms = getPossibleTerms(list(corpusImplicit.values()) + list(corpusExplicit.values()))
	terms = [t for t in terms if t not in forbiddenTerms]
	n = len(terms)
	print(f'Total terms: {n}')
	total = sum(math.comb(n, k) for k in range(1, 8))
	print(f'Naive total queries (up to 7 terms): {total:.4e}')

	# Step 1: Build inverted index (term -> set of documents containing it)
	spanCorpus = {k: ' '.join(v) for k, v in corpusImplicit.items()}
	invertedIndex = {}
	for term in terms:
		t = trees.QueryTree('OR', [term])
		hits = t.search(spanCorpus)
		invertedIndex[term] = set(hits)

	print(f'Corpus size: {len(spanCorpus)} files')
	print(f'Inverted index built for {len(invertedIndex)} terms')

	# Step 2: Greedy set cover (up to 7 terms, stop at 13+ docs)
	covered = set()
	selectedTerms = []
	for i in range(7):
		bestTerm = None
		bestGain = 0
		for term, docs in invertedIndex.items():
			gain = len(docs - covered)
			if gain > bestGain:
				bestGain = gain
				bestTerm = term
		if bestTerm is None or bestGain == 0:
			break
		selectedTerms.append(bestTerm)
		covered |= invertedIndex[bestTerm]
		print(f'  Pick {i + 1}: {bestTerm!r} (+{bestGain} docs, total {len(covered)})')
		# Step 3: Stop early if we reach 13+ documents
		if len(covered) >= 13:
			break

	print(f'\nGreedy query {len(selectedTerms)} terms, {len(covered)} docs covered ({len(covered) / 25:.3f}):')
	query = trees.QueryTree('OR', selectedTerms)
	print(f'  {query}')

	referenceCorpus = ngram.loadDocuments(pathlib.Path(r'D:\systematic-mapping\corpora\Contain Puzzle'))
	referenceSpanCorpus = {k: ' '.join(v) for k, v in referenceCorpus.items()}
	hits = query.search(referenceSpanCorpus)
	print(f'Found {len(hits)}/153 ({len(hits) / 153:.3f}) articles in the reference corpus')
