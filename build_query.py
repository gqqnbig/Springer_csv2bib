import logging
import pathlib
import re
import sys

import numpy as np
from plum import dispatch
from sklearn.feature_extraction.text import CountVectorizer

import ngram
import search_trees


def filterTerms(terms):
	forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
						 'all',  # probably 'all rights reserved'
						 'can', 'across'
						 ]
	forbiddenStartEnd = [r'\w{1,2}',  # stop words
						 'and', 'the', 'for', 'into',
						 'this', 'that', 'such', 'they',
						 'their', 'our', 'these',
						 'with', 'which', 'from',
						 'while', 'have']

	exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	filtered = []
	for t in terms:
		if re.search(exp1, t):
			continue
		if re.search(exp2, t):
			continue
		filtered.append(t)
	return filtered


def loadCorpus(folders: list) -> tuple[list, np.ndarray, list[list]]:
	"""
	:param folders: list of string or list of tuple.
			If the element is a tuple, a first element if the folder path, the second element is the weight of this corpus.
	:return: list of terms, document-term matrix
	 		list of doc names per folder
	"""
	# print('Loading corpus text')
	allDocs = []
	docNames = []
	for folder in folders:
		corpus = ngram.loadDocuments(pathlib.Path(folder))
		allDocs.extend(' '.join(v) for v in corpus.values())
		docNames.append(list(corpus.keys()))

	# print('Encoding to matrix')
	# possible term: Game of 24
	vectorizer = CountVectorizer(ngram_range=(1, 3), binary=True, token_pattern=r'\w+')
	tdm = vectorizer.fit_transform(allDocs)
	allTerms = vectorizer.get_feature_names_out().tolist()
	# print(f'Raw terms from vectorizer: {len(allTerms)}')

	# Filter unwanted terms, then rebuild matrix with clean vocabulary
	terms = filterTerms(allTerms)
	# print(f'Terms after filtering: {len(terms)}')

	# print('Shrinking')
	vocab = vectorizer.vocabulary_
	keepIndices = [vocab[t] for t in terms]
	tdm = tdm[:, keepIndices].toarray().astype(bool)

	return terms, tdm, docNames


def getRecallNp(hitsInPositiveDocs: np.ndarray, ap, zeroDivision=1):
	"""

	:param hitsInPositiveDocs: true positives
	:param ap: actual positives
	:return:
	"""
	return hitsInPositiveDocs / ap if ap > 0 else np.full(hitsInPositiveDocs.shape, zeroDivision, dtype=float)


def getPrecisionNp(hitsInPositiveDocs: np.ndarray, totalHits: np.ndarray, zeroDivision=1):
	"""

	:param hitsInPositiveDocs: true positives
	:param totalHits: total predicted positives
	:return:
	"""
	out = np.full(hitsInPositiveDocs.shape, zeroDivision, dtype=float)
	np.divide(hitsInPositiveDocs, totalHits, out=out, where=totalHits > 0)
	return out


def sortAtomsByRecall(adm: search_trees.TermDocumentMatrix, minPrecision: float) -> list:
	"""

	:param poolSize:
	:param adm: the first index is row, the second index is column.
	:param positiveDocs:
	:return:
	"""
	mask = adm.documentWeights > 0
	if not mask.any():
		return []

	truePositives = adm.getWeightedSum(mask)
	positiveDocs = adm.documentWeights[mask].sum()

	mask = adm.documentWeights < 0
	falsePositives = -adm.getWeightedSum(mask)

	recall = getRecallNp(truePositives, positiveDocs)
	precision = getPrecisionNp(truePositives, truePositives + falsePositives)

	valid_indices = np.where(precision >= minPrecision)[0]
	sorted_valid = valid_indices[np.argsort(recall[valid_indices], descending=True)]
	return sorted_valid


def sortAtomsByPrecision(admm: search_trees.TermDocumentMatrix, minRecall: float) -> list:
	"""

	:param admm:
	:param minRecall: The caller should specify a min recall.
					Otherwise this function may return very unique phrases that appears in the positive corpora.
	:return:
	"""
	mask = admm.documentWeights < 0
	if not mask.any():
		return []
	falsePositives = -admm.getWeightedSum(mask)

	mask = admm.documentWeights > 0
	truePositives = admm.getWeightedSum(mask)
	positiveDocs = admm.documentWeights[mask].sum()

	precision = getPrecisionNp(truePositives, truePositives + falsePositives)

	recall = getRecallNp(truePositives, positiveDocs)
	valid_indices = np.where(recall >= minRecall)[0]
	sorted_valid = valid_indices[np.argsort(precision[valid_indices], descending=True)]
	return sorted_valid


def greedyBuild(adm: np.ndarray, nPos: int, bestRecallAtomIndices: list, bestPrecisionAtomIndices: list, atoms,
				targetRecall, targetPrecision, maxLeafAtoms=6):
	if bestRecallAtomIndices:
		t = search_trees.DocumentSearchAtom(bestRecallAtomIndices[0])
		nextRecallIndex = 1
		nextPrecisionIndex = 0
	else:
		t = search_trees.DocumentSearchAtom(bestPrecisionAtomIndices[0])
		nextRecallIndex = 0
		nextPrecisionIndex = 1

	while len(t.getLeaves()) < maxLeafAtoms:
		recall, precision = t.getRecallPrecision(adm, nPos)
		print(f'{t.toString(atoms)}, recall={recall:.3f}, precision={precision:.3f}')

		if recall < targetRecall:
			# pull a term from bestRecallTermIndices to increase recall
			while nextRecallIndex < len(bestRecallAtomIndices):
				at = search_trees.DocumentSearchAtom(bestRecallAtomIndices[nextRecallIndex])
				nextRecallIndex += 1
				if t.operator == 'OR':
					t.children.append(at)
					t1 = t
				else:
					t1 = search_trees.DocumentSearchFormula('OR', [t, at])

				r, p = t1.getRecallPrecision(adm, nPos)
				assert r >= recall
				if r > recall:
					t = t1
					break
				elif t.operator == 'OR':
					t.children.pop()
			else:
				print(f'bestRecallAtomIndices has been exhausted, but recall can\'t reach the target value.')
				return None
		elif precision < targetPrecision:
			# pull a term from bestPrecisionTermIndices to increase precision
			while nextPrecisionIndex < len(bestPrecisionAtomIndices):
				at = search_trees.DocumentSearchAtom(bestPrecisionAtomIndices[nextPrecisionIndex])
				nextPrecisionIndex += 1

				if t.operator == 'AND':
					t.children.append(at)
					t1 = t
				else:
					t1 = search_trees.DocumentSearchFormula('AND', [t, at])

				r, p = t.getRecallPrecision(adm, nPos)
				assert p >= precision
				if p > precision:
					t = t1
					break
				elif t.operator == 'AND':
					t.children.pop()
			else:
				print(f'bestRecallAtomIndices has been exhausted, but recall can\'t reach the target value.')
				return None

		else:
			return t


def buildAndFormulas(adm: search_trees.TermDocumentMatrix, atomIndices: list, targetRecall, targetPrecision, startingAtomIndex=0, maxLeafAtoms=6):
	"""
	'and' increases precision and reduces recall.
	"""
	remaining = list(atomIndices)
	t = search_trees.DocumentSearchAtom(remaining[startingAtomIndex])

	while len(t.getLeaves()) < maxLeafAtoms:
		recall, precision = t.getRecallPrecision(adm.matrix, adm.documentWeights)
		# print(f'{t.toString(adm.atoms)}, recall={recall:.3f}, precision={precision:.3f}')

		if recall < targetRecall:
			# Adding an AND atom never increases recall.
			return None
		if precision >= targetPrecision:
			return t

		# Greedy: try every remaining atom and pick the one that increases precision the most
		bestP = precision
		bestAtomIndex = None
		for i in range(startingAtomIndex, len(remaining)):
			at = search_trees.DocumentSearchAtom(remaining[i])
			if t.operator == 'AND':
				t.children.append(at)
				r, p = t.getRecallPrecision(adm.matrix, adm.documentWeights)
				t.children.pop()
			else:
				t1 = search_trees.DocumentSearchFormula('AND', [t, at])
				r, p = t1.getRecallPrecision(adm.matrix, adm.documentWeights)
			if r < targetRecall:
				continue
			if p > bestP:
				bestP = p
				bestAtomIndex = i

		if bestAtomIndex is None:
			# print(f'No remaining atom can increase precision beyond {precision:.3f}.')
			return None

		at = search_trees.DocumentSearchAtom(remaining[bestAtomIndex])
		if t.operator == 'AND':
			t.children.append(at)
		else:
			t = search_trees.DocumentSearchFormula('AND', [t, at])
		del remaining[bestAtomIndex]
	return None


def buildOrFormula(adm: search_trees.TermDocumentMatrix, formulas: list, targetRecall, targetPrecision, startingFormulaIndex=0, maxLeafAtoms=6):
	t = formulas[startingFormulaIndex]
	worklist = list(formulas)

	while len(t.getLeaves()) < maxLeafAtoms:
		recall, precision = t.getRecallPrecision(adm.matrix, adm.documentWeights)
		# print(f'{t.toString(atoms)}, recall={recall:.3f}, precision={precision:.3f}')

		if precision < targetPrecision:
			return None
		if recall >= targetRecall:
			return t

		# Greedy: try every remaining formula and pick the one that increases recall the most
		bestR = recall
		bestFomula = None
		idx = -1
		for i in range(startingFormulaIndex + 1, len(worklist)):
			formula = worklist[i]
			if formula is None:
				continue

			if t.operator == 'OR':
				t.children.append(formula)
				r, p = t.getRecallPrecision(adm.matrix, adm.documentWeights)
				# print(f'Trying {t.toString(atoms)}, recall={r:.3f}, precision={p:.3f}')
				t.children.pop()
			else:
				t1 = search_trees.DocumentSearchFormula('OR', [t, formula])
				r, p = t1.getRecallPrecision(adm.matrix, adm.documentWeights)
			# print(f'Trying {t1.toString(atoms)}, recall={r:.3f}, precision={p:.3f}')
			if p < targetPrecision:
				continue
			if r > bestR:
				bestR = r
				bestFomula = formula
				idx = i

		if bestFomula is None:
			# print(f'No other formula can increase precision beyond {targetRecall:.3f}.')
			return None

		if t.operator == 'OR':
			t.children.append(bestFomula)
		else:
			t = search_trees.DocumentSearchFormula('OR', [t, bestFomula])
		worklist[idx] = None
	return None


def _removeSameAtoms(formulas: list[search_trees.DocumentSearchFormula]):
	result = [formulas[0]]
	for i in range(1, len(formulas)):
		if formulas[i].operator == 'ATOM' and result[-1].operator == 'ATOM' and \
				formulas[i].children[0] == result[-1].children[0]:
			continue

		result.append(formulas[i])
	return result


# @dispatch
# def buildQueryFromCorpora(poolSize, positiveCorpora, negativeCorpora):
# 	"""
# 	Build a term-document matrix from all corpora, then rank atoms by recall on positives.
#
# 	:param poolSize: number of top atoms to return
# 	:param positiveCorpora: list of folder paths for positive documents
# 	:param negativeCorpora: list of folder paths for negative documents
# 	:return: atoms, adm, nPos, termIndices
# 	"""
# 	atoms, adm, docNames = loadCorpus(positiveCorpora + negativeCorpora)
# 	# print('atom-document matrix has been prepared.')
# 	# adm: the first index is row, the second index is column.
# 	nPos = sum(docNames[:len(positiveCorpora)])
# 	# dst = search_trees.DocumentSearchAtom(87)
# 	# print(dst.search(adm))
# 	# print(dst.getRecallPrecision(adm, nPos))
#
# 	print(f'Atom-document matrix: {adm.shape} ({nPos} positive, {adm.shape[0] - nPos} negative docs)')
#
# 	andFormulas = []
# 	if negativeCorpora:
# 		# Rank atoms by precision (high positive hit rate, low negative hit rate)
# 		bestPrecisionTermIndices = pickAtomsTopPrecision(poolSize, adm, nPos, 0.3)
#
# 		for i in range(len(bestPrecisionTermIndices)):
# 			t = buildAndFormulas(adm, nPos, bestPrecisionTermIndices, atoms, 0.4, 0.4, startingAtomIndex=i)
# 			if t is not None:
# 				r, p = t.getRecallPrecision(adm, nPos)
# 				print(f'found {t.toString(atoms)}\trecall={r:.3f}, precision={p:.3f}')
# 				andFormulas.append(t)
#
# 		print(f'{len(andFormulas)} and-formulas')
# 	else:
# 		print('Negative corpora are missing. precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')
#
# 	# x = atoms[bestPrecisionTermIndices[0]]
# 	# print(f'Top precision atom: {x}')
# 	# for folder in positiveCorpora:
# 	# 	corpus = ngram.loadDocuments(pathlib.Path(folder))
# 	# 	for file, content in corpus.items():
# 	# 		if x in ' '.join(content):
# 	# 			print(file)
# 	# exit(0)
#
# 	if positiveCorpora:
# 		# Rank atoms by recall on positive documents
# 		bestRecallTermIndices = pickAtomsTopRecall(poolSize, adm, nPos, 0.3)
# 		andFormulas.extend([search_trees.DocumentSearchAtom(i) for i in bestRecallTermIndices])
# 	else:
# 		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')
#
# 	print('Combining to OR-formulas')
# 	andFormulas = sorted(andFormulas, reverse=True, key=lambda e: e.getRecallPrecision(adm, nPos)[0])
# 	andFormulas = _removeSameAtoms(andFormulas)
# 	andFormulas = andFormulas[:poolSize]
#
# 	for i in range(len(andFormulas)):
# 		t = buildOrFormula(adm, nPos, andFormulas, atoms, 0.9, 0.5, startingFormulaIndex=i)
# 		if t is not None:
# 			print('found')
# 			t.explain(adm, nPos, atoms)
# 			print()


@dispatch
def buildQueryFromCorpora(poolSize, weightedCorpora, targetPrecision=0.52, targetRecall=0.61):
	"""
	Build a term-document matrix from all corpora, then rank atoms by recall on positives.

	:param poolSize: number of top atoms to return
	:param positiveCorpora: list of folder paths for positive documents
	:param negativeCorpora: list of folder paths for negative documents
	:return: atoms, adm, nPos, termIndices
	"""
	decay = 0.8

	atoms, matrix, docNames = loadCorpus([item[0] for item in weightedCorpora])
	# adm: the first index is row (documents), the second index is column (atoms).
	docWeights = []
	for i in range(len(weightedCorpora)):
		docWeights.extend([weightedCorpora[i][1]] * len(docNames[i]))
	docWeights = np.array(docWeights)

	adm = search_trees.TermDocumentMatrix(atoms, matrix, docWeights)
	andFormulas: list[search_trees.DocumentSearchFormula] = []

	randomGuessPrecision = (docWeights > 0).sum() / len(docWeights)
	randomGuessPrecision = 1 - (1 - randomGuessPrecision) * 0.9
	# Best recall atoms must do better than random guess.
	bestRecallTermIndices = sortAtomsByRecall(adm, randomGuessPrecision)
	bestRecallTermIndices = bestRecallTermIndices[:poolSize].tolist()
	# for i in bestRecallTermIndices:
	# 	print(adm.atoms[i])

	if bestRecallTermIndices:
		for i in range(len(bestRecallTermIndices)):
			t = buildAndFormulas(adm, bestRecallTermIndices, targetRecall * decay * decay, randomGuessPrecision, startingAtomIndex=i)
			if t is not None:
				r, p = t.getRecallPrecision(adm.matrix, adm.documentWeights)
				print(f'found {t.toString(atoms)}\trecall={r:.3f}, precision={p:.3f}')
				andFormulas.append(t)

		print(f'{len(andFormulas)} and-formulas')
	else:
		logger.info('High precision atoms are empty.')
		print('Negative corpora are missing. precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')

	# It's OK to give me unique phrases, as long as they appear in at least 3 documents.
	bestPrecisionTermIndices = sortAtomsByPrecision(adm, 3.0 / (docWeights > 0).sum())
	bestPrecisionTermIndices = bestPrecisionTermIndices[:poolSize].tolist()
	andFormulas.extend([search_trees.DocumentSearchAtom(i) for i in bestPrecisionTermIndices])

	print('Combining to OR-formulas')
	andFormulas = sorted(andFormulas, reverse=True, key=lambda e: e.getRecallPrecision(adm.matrix, adm.documentWeights)[0])
	andFormulas = _removeSameAtoms(andFormulas)
	andFormulas = andFormulas[:poolSize]

	for i in range(len(andFormulas)):
		t = buildOrFormula(adm, andFormulas, targetRecall * decay, targetPrecision * decay, startingFormulaIndex=i)
		if t is not None:
			print('found')
			t.explain(adm)
			print()

	return
	if bestPrecisionTermIndices:
		for i in range(len(bestPrecisionTermIndices)):
			t = buildAndFormulas(adm, bestPrecisionTermIndices, targetRecall * decay * decay, targetPrecision * decay * decay, startingAtomIndex=i)
			if t is not None:
				r, p = t.getRecallPrecision(adm.matrix, adm.documentWeights)
				print(f'found {t.toString(atoms)}\trecall={r:.3f}, precision={p:.3f}')
				andFormulas.append(t)

		print(f'{len(andFormulas)} and-formulas')
	else:
		logger.info('High precision atoms are empty.')
		print('Negative corpora are missing. precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')

	# x = atoms[bestPrecisionTermIndices[0]]
	# print(f'Top precision atom: {x}')
	# for folder in positiveCorpora:
	# 	corpus = ngram.loadDocuments(pathlib.Path(folder))
	# 	for file, content in corpus.items():
	# 		if x in ' '.join(content):
	# 			print(file)
	# exit(0)

	if bestRecallTermIndices:
		# Rank atoms by recall on positive documents
		andFormulas.extend([search_trees.DocumentSearchAtom(i) for i in bestRecallTermIndices])
	else:
		logger.info('High recall atoms are empty.')
		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')


def _explainSingleAtomCore(atom: str, atoms, adm, weights, docNames):
	i = atoms.index(atom)
	t = search_trees.DocumentSearchAtom(i)
	t.explain(adm, weights, atoms, [y for x in docNames for y in x])


@dispatch
def explainSingleAtom(atom: str, positiveCorpora, negativeCorpora):
	atoms, adm, docNames = loadCorpus(positiveCorpora + negativeCorpora)
	# print('atom-document matrix has been prepared.')
	# adm: the first index is row (documents), the second index is column (atoms).
	weights = []
	for i in range(len(docNames)):
		if i < len(positiveCorpora):
			w = 1
		else:
			w = -1
		weights.extend([w] * len(docNames[i]))
	_explainSingleAtomCore(atom, atoms, adm, weights, docNames)


@dispatch
def explainSingleAtom(atom: str, weightedCorpora: list):
	"""

	:param atom:
	:param weightedCorpora: folder name and weight
	:return:
	"""
	atoms, adm, docNames = loadCorpus([item[0] for item in weightedCorpora])
	# adm: the first index is row (documents), the second index is column (atoms).
	weights = []
	for i in range(len(weightedCorpora)):
		weights.extend([weightedCorpora[i][1]] * len(docNames[i]))

	_explainSingleAtomCore(atom, atoms, adm, weights, docNames)


logger = logging.getLogger('QueryBuilder')

if __name__ == '__main__':
	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200

	# explainSingleAtom('computational',
	# 				  [(r'D:\systematic-mapping\corpora\Contain Puzzle', 1),
	# 				   (r'D:\systematic-mapping\corpora\Not contain Puzzle', 1),
	# 				   (r'B:\not in scope', -1)])
	#
	# print('equal weight')
	# explainSingleAtom('computational',
	# 				  [r'D:\systematic-mapping\corpora\Contain Puzzle',
	# 				   r'D:\systematic-mapping\corpora\Not contain Puzzle'],
	# 				  [r'B:\not in scope'])
	# exit(0)

	buildQueryFromCorpora(
		poolSize,
		[(r'D:\systematic-mapping\corpora\Contain Puzzle', 1),
		 (r'D:\systematic-mapping\corpora\Not contain Puzzle', 1),
		 (r'B:\not in scope', -1)],
	)
