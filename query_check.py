import itertools
import pathlib
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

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

	spanCorpusImplicit = {k: ' '.join(v) for k, v in corpusImplicit.items()}
	spanCorpusExplicit = {k: ' '.join(v) for k, v in corpusExplicit.items()}
	spanCorpusNegative = {k: ' '.join(v) for k, v in corpusNegative.items()}

	forbiddenTerms = ['1', 'reason', 'reasoning', 'puzzle']
	terms = getPossibleTerms(list(corpusImplicit.values()) + list(corpusExplicit.values()))
	terms = [t for t in terms if t not in forbiddenTerms]
	print(f'Total terms: {len(terms)}')

	# Build term-document matrix with CountVectorizer
	allDocs = (list(spanCorpusImplicit.values())
			   + list(spanCorpusExplicit.values())
			   + list(spanCorpusNegative.values()))
	nImp = len(spanCorpusImplicit)
	nExp = len(spanCorpusExplicit)
	nNeg = len(spanCorpusNegative)

	vocab = {term: idx for idx, term in enumerate(terms)}
	vectorizer = CountVectorizer(vocabulary=vocab, ngram_range=(1, 4),
								 binary=True, token_pattern=r'\w+')
	tdm = vectorizer.fit_transform(allDocs).toarray().astype(bool)
	print(f'Term-document matrix: {tdm.shape}')

	y_true = np.array([1] * (nImp + nExp) + [0] * nNeg)
	weights = np.array([2.0] * nImp + [1.0] * nExp + [1.0] * nNeg)
	weighted_y_true = weights * y_true
	total_true_weight = weighted_y_true.sum()

	# Top-K terms for AND candidates
	TOP_K = 200
	pos_hits = tdm[:nImp + nExp].sum(axis=0)
	neg_hits = tdm[nImp + nExp:].sum(axis=0)
	top_indices = np.argsort(pos_hits - neg_hits)[-TOP_K:]
	topTerms = [terms[i] for i in top_indices]
	print(f'Top {TOP_K} terms selected for AND candidates')

	# AND pair hit vectors
	and_pairs = list(itertools.combinations(range(TOP_K), 2))
	and_hits = np.zeros((len(allDocs), len(and_pairs)), dtype=bool)
	for idx, (a, b) in enumerate(and_pairs):
		and_hits[:, idx] = tdm[:, top_indices[a]] & tdm[:, top_indices[b]]
	print(f'AND candidates: {len(and_pairs)}')

	# All candidate hit vectors: single terms + AND pairs
	all_hits = np.hstack([tdm, and_hits])
	clause_info = [(t,) for t in terms] + [(topTerms[a], topTerms[b]) for a, b in and_pairs]
	print(f'Total candidates: {all_hits.shape[1]}')

	# Greedy DNF search: build query up to 7 OR clauses
	y_pred = np.zeros(len(allDocs), dtype=bool)
	selectedClauses = []
	for i in range(7):
		new_preds = y_pred[:, None] | all_hits
		sum_tp = new_preds.T @ weighted_y_true
		sum_pred = new_preds.T @ weights
		wP = np.divide(sum_tp, sum_pred, out=np.zeros_like(sum_tp), where=sum_pred > 0)
		wR = sum_tp / total_true_weight
		scores = wP + wR

		best_idx = int(np.argmax(scores))
		bestWP, bestWR = wP[best_idx], wR[best_idx]

		y_pred = y_pred | all_hits[:, best_idx]
		selectedClauses.append(clause_info[best_idx])

		label = ' AND '.join(clause_info[best_idx])
		print(f'  Pick {i + 1}: {label!r} (wP={bestWP:.3f}, wR={bestWR:.3f})')
		if bestWP > 0.5 and bestWR > 0.5:
			print('  ** Both thresholds met! **')
			break

	# Build final QueryTree for display
	orChildren = []
	for clause in selectedClauses:
		if len(clause) == 1:
			orChildren.append(clause[0])
		else:
			orChildren.append(trees.QueryTree('AND', list(clause)))
	query = trees.QueryTree('OR', orChildren)
	print(f'\nFinal query ({len(selectedClauses)} clauses):')
	print(f'  {query}')

	sum_tp = y_pred @ weighted_y_true
	sum_pred = y_pred @ weights
	wP = sum_tp / sum_pred if sum_pred > 0 else 0
	wR = sum_tp / total_true_weight

	print(f'  Weighted Precision: {wP:.3f}  Weighted Recall: {wR:.3f}')
