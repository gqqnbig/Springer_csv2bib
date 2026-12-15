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


def calculateConfusionMatrix(query: trees.QueryTree, spanImplicit: dict, spanExplicit: dict, spanNegative: dict):
	"""Print confusion matrix for a query against positive and negative corpora."""
	tpImplicit = len(query.search(spanImplicit))
	fnImplicit = len(spanImplicit) - tpImplicit
	tpExplicit = len(query.search(spanExplicit))
	fnExplicit = len(spanExplicit) - tpExplicit
	fp = len(query.search(spanNegative))
	tn = len(spanNegative) - fp

	tp = tpImplicit + tpExplicit
	fn = fnImplicit + fnExplicit
	precision = tp / (tp + fp) if (tp + fp) > 0 else 0
	recall = tp / (tp + fn) if (tp + fn) > 0 else 0

	# print(f'                  Predicted +   Predicted -')
	# print(f'  Actual Imp      TP={tpImplicit:<10d} FN={fnImplicit:<10d}  ({len(spanImplicit)} total)')
	# print(f'  Actual Exp      TP={tpExplicit:<10d} FN={fnExplicit:<10d}  ({len(spanExplicit)} total)')
	# print(f'  Actual -        FP={fp:<10d} TN={tn:<10d}  ({len(spanNegative)} total)')
	# print(f'  Precision: {precision:.3f}  Recall: {recall:.3f}')

	weightedTP = 2 * tpImplicit + tpExplicit
	weightedFN = 2 * fnImplicit + fnExplicit
	weightedPrecision = weightedTP / (weightedTP + fp) if (weightedTP + fp) > 0 else 0
	weightedRecall = weightedTP / (weightedTP + weightedFN) if (weightedTP + weightedFN) > 0 else 0
	# print(f'  Weighted Precision: {weightedPrecision:.3f}  Weighted Recall: {weightedRecall:.3f}')
	return weightedPrecision, weightedRecall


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

	# Pre-score individual terms: keep top-K by positive hit rate for AND candidate pool
	print('Pre-scoring individual terms...')
	spanPositive = {**spanCorpusImplicit, **spanCorpusExplicit}
	termPosHits = {}
	termNegHits = {}
	for term in terms:
		tq = trees.QueryTree('OR', [term])
		termPosHits[term] = set(tq.search(spanPositive))
		termNegHits[term] = set(tq.search(spanCorpusNegative))

	# Top-K terms by (positive hits - negative hits ratio) for AND pairing
	TOP_K = 200
	def termScore(t):
		p = len(termPosHits[t])
		n = len(termNegHits[t])
		return p - n if p > 0 else -9999
	topTerms = sorted(terms, key=termScore, reverse=True)[:TOP_K]
	print(f'Top {TOP_K} terms selected for AND candidates')

	# Build AND candidate clauses from pairs of top terms
	andClauses = []
	for a, b in itertools.combinations(topTerms, 2):
		andClauses.append(trees.QueryTree('AND', [a, b]))
	print(f'AND candidates: {len(andClauses)}')

	# All candidate clauses: single terms + AND pairs
	singleClauses = [t for t in terms]
	allClauses = singleClauses + andClauses

	# Greedy DNF search: build query up to 7 OR clauses
	selectedClauses = []
	for i in range(7):
		bestClause = None
		bestScore = -1
		count = 0
		for clause in allClauses:
			if clause in selectedClauses:
				continue
			count += 1
			if count % 5000 == 0:
				print(f'  {count}/{len(allClauses)}')

			candidate = trees.QueryTree('OR', selectedClauses + [clause])
			wP, wR = calculateConfusionMatrix(candidate, spanCorpusImplicit, spanCorpusExplicit, spanCorpusNegative)
			score = wP + wR
			if score > bestScore:
				bestScore = score
				bestClause = clause
				bestWP, bestWR = wP, wR
		if bestClause is None:
			break
		selectedClauses.append(bestClause)
		print(f'  Pick {i + 1}: {bestClause} (wP={bestWP:.3f}, wR={bestWR:.3f})')
		if bestWP > 0.5 and bestWR > 0.5:
			print('  ** Both thresholds met! **')
			break

	print(f'\nFinal query ({len(selectedClauses)} clauses):')
	query = trees.QueryTree('OR', selectedClauses)
	print(f'  {query}')
	calculateConfusionMatrix(query, spanCorpusImplicit, spanCorpusExplicit, spanCorpusNegative)
