import itertools
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import ngram
import trees


def filterTerms(terms):
	# forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
	# 					 'that']
	forbiddenStartEnd = [r'\w{1,2}',  # stop words
						 'and', 'the', 'for',
						 'this', 'that', 'they',
						 'their', 'our', 'these',
						 'with', 'which', 'from',
						 'while', 'have']

	# exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	filtered = []
	for t in terms:
		# if re.search(exp1, t):
		# 	continue
		if re.search(exp2, t):
			continue
		filtered.append(t)
	return filtered


def loadCorpus(folders):
	"""
	:param folders: list of folder paths
	:return: list of terms, document-term matrix, and list of doc counts per folder
	"""
	allDocs = []
	docCounts = []
	for folder in folders:
		corpus = ngram.loadDocuments(pathlib.Path(folder))
		allDocs.extend(' '.join(v) for v in corpus.values())
		docCounts.append(len(corpus))

	# possible term: Game of 24
	vectorizer = CountVectorizer(ngram_range=(1, 3), binary=True, token_pattern=r'\w+')
	tdm = vectorizer.fit_transform(allDocs)
	allTerms = vectorizer.get_feature_names_out().tolist()
	# print(f'Raw terms from vectorizer: {len(allTerms)}')

	# Filter unwanted terms, then rebuild matrix with clean vocabulary
	terms = filterTerms(allTerms)
	# print(f'Terms after filtering: {len(terms)}')

	keepIndices = [allTerms.index(t) for t in terms]
	tdm = tdm[:, keepIndices].toarray().astype(bool)

	return terms, tdm, docCounts


def pickTermsTopRecall(poolSize: int, tdm):
	nDocs = tdm.shape[0]
	term_recall = tdm.sum(axis=0) / nDocs
	top_indices = np.argsort(term_recall, descending=True)[:poolSize]
	return top_indices


def pickTermsTopPrecision(poolSize: int, tdmPos, tdmNeg):
	pos_hits = tdmPos.sum(axis=0)
	neg_hits = tdmNeg.sum(axis=0)
	total_hits = pos_hits + neg_hits
	precision = np.divide(pos_hits, total_hits, out=np.zeros(len(pos_hits), dtype=float), where=total_hits > 0)
	top_indices = np.argsort(precision, descending=True)[:poolSize]
	return top_indices


def getRecallPrecision(formula, admPos, admNeg):
	nPos = admPos.shape[0]
	nNeg = admNeg.shape[0]

	posHits = formula.evaluate(admPos).sum() if nPos > 0 else 0
	negHits = formula.evaluate(admNeg).sum() if nNeg > 0 else 0
	totalHits = posHits + negHits

	recall = posHits / nPos if nPos > 0 else 1
	precision = posHits / totalHits if totalHits > 0 else 0

	return recall, precision


def buildFormula(
	atoms, admPos, admNeg,
	bestRecallAtomIndices, bestPrecisionAtomIndices,
	minRecall=0.8, minPrecision=0.8,
):
	# 1. Handle missing corpora / empty candidate pools
	hasRecallPool = len(bestRecallAtomIndices) > 0
	hasPrecisionPool = len(bestPrecisionAtomIndices) > 0

	if not hasRecallPool and not hasPrecisionPool:
		return None

	# 2. Pick starting atom
	if hasRecallPool:
		formula = Atom(bestRecallAtomIndices[0], atoms)
		recallCursor = 1
		precisionCursor = 0
	else:
		formula = Atom(bestPrecisionAtomIndices[0], atoms)
		recallCursor = 0
		precisionCursor = 1

	# 3. Iteratively refine formula until thresholds are met or pools are exhausted
	while True:
		recall, precision = getRecallPrecision(formula, admPos, admNeg)

		recallOk =  recall >= minRecall
		precisionOk = precision >= minPrecision

		if not precisionOk:
			if precisionCursor >= len(bestPrecisionAtomIndices):
				break
			nextAtom = Atom(bestPrecisionAtomIndices[precisionCursor], atoms)
			precisionCursor += 1
			formula = And(formula, nextAtom)

		elif not recallOk:
			if recallCursor >= len(bestRecallAtomIndices):
				break
			nextAtom = Atom(bestRecallAtomIndices[recallCursor], atoms)
			recallCursor += 1
			formula = Or(formula, nextAtom)
        else:
            return formula

    print(f'No satisfying formula. Current best one is {formula}. Recall is {recall}. Precision is {precision}')
	return None

def buildAndFormulas(
	atoms, admPos, admNeg,
	bestRecallAtomIndices, bestPrecisionAtomIndices,
	minPrecision=0.8, maxAtoms=3,
):
	candidateIndices = (
		bestPrecisionAtomIndices
		if len(bestPrecisionAtomIndices) > 0
		else bestRecallAtomIndices
	)

	if len(candidateIndices) == 0 or maxAtoms < 1:
		return []

	satisfyingFormulas = []

	for startIdx in range(len(candidateIndices)):
		formula = Atom(candidateIndices[startIdx], atoms)
		atomCount = 1
		cursor = startIdx + 1

		while True:
			recall, precision = getRecallPrecision(formula, admPos, admNeg)

			if precision >= minPrecision:
				satisfyingFormulas.append(formula)
				break

			# Stop expanding if further ANDs cannot improve precision or hit budget is reached
			if recall == 0.0 or atomCount >= maxAtoms or cursor >= len(candidateIndices):
				break

			nextAtom = Atom(candidateIndices[cursor], atoms)
			cursor += 1
			formula = And(formula, nextAtom)
			atomCount += 1

	return satisfyingFormulas


def buildQueryFromCorpora(poolSize: int, positiveCorpora: list[str] = [], negativeCorpora: list[str] = []):
	"""
	Public entry point: builds a search query (propositional formula) from document corpora.
	Internally operates on atomic formulas (atoms) and composite formulas.
	"""
	atoms, adm, docCounts = loadCorpus(positiveCorpora + negativeCorpora)
	nPos = sum(docCounts[:len(positiveCorpora)])
	nNeg = sum(docCounts[len(positiveCorpora):])
	print(f'Atom-document matrix: {adm.shape} ({nPos} positive, {nNeg} negative docs)')

	if positiveCorpora:
		bestRecallAtomIndices = pickAtomsTopRecall(poolSize, adm[:nPos])
	else:
		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')
		bestRecallAtomIndices = []

	if negativeCorpora:
		bestPrecisionAtomIndices = pickAtomsTopPrecision(poolSize, adm[:nPos], adm[nPos:])
	else:
		print('Negative corpora are missing. Precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')
		bestPrecisionAtomIndices = []

	top = 20
	posHits = adm[:nPos].sum(axis=0) if nPos > 0 else np.zeros(adm.shape[1])
	negHits = adm[nPos:].sum(axis=0) if nNeg > 0 else np.zeros(adm.shape[1])

	seen = set()
	candidateAtomIndices = list(bestRecallAtomIndices[:top]) + list(bestPrecisionAtomIndices[:top])
	for i in candidateAtomIndices:
		if i in seen:
			continue
		seen.add(i)

		parts = [f'{atoms[i]!r}']
		recall = posHits[i] / nPos if nPos > 0 else 1
		parts.append(f'recall={recall:.3f}')
		total = posHits[i] + negHits[i]
		prec = posHits[i] / total if total > 0 else 0
		parts.append(f'precision={prec:.3f}')
		# parts.append(f'pos={pos_hits[i]}')
		# parts.append(f'neg={neg_hits[i]}')
		print(", ".join(parts))


if __name__ == '__main__':
	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200

	buildQueryFromCorpora(
		poolSize,
		positiveCorpora=[r'D:\systematic-mapping\corpora\Contain Puzzle', r'D:\systematic-mapping\corpora\Not contain Puzzle'],
		negativeCorpora=[],
	)
