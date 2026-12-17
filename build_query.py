import pathlib
import re
import sys

import numpy as np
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


def loadCorpus(folders):
	"""
	:param folders: list of folder paths
	:return: list of terms, document-term matrix, and list of doc counts per folder
	"""
	# print('Loading corpus text')
	allDocs = []
	docCounts = []
	for folder in folders:
		corpus = ngram.loadDocuments(pathlib.Path(folder))
		allDocs.extend(' '.join(v) for v in corpus.values())
		docCounts.append(len(corpus))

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

	return terms, tdm, docCounts


def getRecallNp(hitsInPositiveDocs: np.ndarray, ap: int, zeroDivision=1):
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


def pickAtomsTopRecall(poolSize: int, adm: np.ndarray, positiveDocs: int, minPrecision: float) -> list:
	"""

	:param poolSize:
	:param adm: the first index is row, the second index is column.
	:param positiveDocs:
	:return:
	"""
	if positiveDocs == 0:
		return []

	# The first index is row, ie documents.
	# We sum the first axis, but the atom axis still exists.
	pos_hits = adm[:positiveDocs].sum(axis=0)
	# neg_hits = adm[positiveDocs:].sum(axis=0)

	recall = getRecallNp(pos_hits, positiveDocs)
	precision = getPrecisionNp(pos_hits, adm.sum(axis=0))

	valid_indices = np.where(precision >= minPrecision)[0]
	sorted_valid = valid_indices[np.argsort(recall[valid_indices], descending=True)]
	return sorted_valid[:poolSize].tolist()


def pickAtomsTopPrecision(poolSize: int, adm: np.ndarray, positiveDocs: int, minRecall: float) -> list:
	nNeg = adm.shape[0] - positiveDocs
	if nNeg == 0:
		return []

	pos_hits = adm[:positiveDocs].sum(axis=0)

	recall = getRecallNp(pos_hits, positiveDocs)
	precision = getPrecisionNp(pos_hits, adm.sum(axis=0))

	valid_indices = np.where(recall >= minRecall)[0]
	sorted_valid = valid_indices[np.argsort(precision[valid_indices], descending=True)]
	return sorted_valid[:poolSize].tolist()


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


def buildAndClause(adm: np.ndarray, nPos: int, bestPrecisionAtomIndices: list, atoms, targetRecall, targetPrecision, startingAtomIndex=0, maxLeafAtoms=6):
	t = search_trees.DocumentSearchAtom(bestPrecisionAtomIndices[startingAtomIndex])
	remaining = set(bestPrecisionAtomIndices)
	remaining.remove(bestPrecisionAtomIndices[startingAtomIndex])

	while len(t.getLeaves()) < maxLeafAtoms:
		recall, precision = t.getRecallPrecision(adm, nPos)
		# print(f'{t.toString(atoms)}, recall={recall:.3f}, precision={precision:.3f}')

		if precision >= targetPrecision and recall >= targetRecall:
			return t

		# Greedy: try every remaining atom and pick the one that increases precision the most
		bestP = precision
		bestIdx = -1
		for atomIdx in remaining:
			at = search_trees.DocumentSearchAtom(atomIdx)
			if t.operator == 'AND':
				t.children.append(at)
				r, p = t.getRecallPrecision(adm, nPos)
				t.children.pop()
			else:
				t1 = search_trees.DocumentSearchFormula('AND', [t, at])
				r, p = t1.getRecallPrecision(adm, nPos)
			if r < targetRecall:
				continue
			if p > bestP:
				bestP = p
				bestIdx = atomIdx

		if bestIdx == -1:
			# print(f'No remaining atom can increase precision beyond {precision:.3f}.')
			return None

		at = search_trees.DocumentSearchAtom(bestIdx)
		if t.operator == 'AND':
			t.children.append(at)
		else:
			t = search_trees.DocumentSearchFormula('AND', [t, at])
		remaining.remove(bestIdx)


def buildQueryFromCorpora(poolSize, positiveCorpora=[], negativeCorpora=[]):
	"""
	Build a term-document matrix from all corpora, then rank atoms by recall on positives.

	:param poolSize: number of top atoms to return
	:param positiveCorpora: list of folder paths for positive documents
	:param negativeCorpora: list of folder paths for negative documents
	:return: atoms, adm, nPos, termIndices
	"""
	atoms, adm, docCounts = loadCorpus(positiveCorpora + negativeCorpora)
	# print('atom-document matrix has been prepared.')
	# adm: the first index is row, the second index is column.
	nPos = sum(docCounts[:len(positiveCorpora)])
	# dst = search_trees.DocumentSearchAtom(87)
	# print(dst.search(adm))
	# print(dst.getRecallPrecision(adm, nPos))

	print(f'Atom-document matrix: {adm.shape} ({nPos} positive, {adm.shape[0] - nPos} negative docs)')

	if positiveCorpora:
		# Rank atoms by recall on positive documents
		bestRecallTermIndices = pickAtomsTopRecall(poolSize, adm, nPos, 0.3)
	else:
		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')
		bestRecallTermIndices = []

	if negativeCorpora:
		# Rank atoms by precision (high positive hit rate, low negative hit rate)
		bestPrecisionTermIndices = pickAtomsTopPrecision(poolSize, adm, nPos, 0.3)
	else:
		print('Negative corpora are missing. precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')
		bestPrecisionTermIndices = []

	# x = atoms[bestPrecisionTermIndices[0]]
	# print(f'Top precision atom: {x}')
	# for folder in positiveCorpora:
	# 	corpus = ngram.loadDocuments(pathlib.Path(folder))
	# 	for file, content in corpus.items():
	# 		if x in ' '.join(content):
	# 			print(file)
	# exit(0)

	# tree = greedyBuild(adm, nPos, bestRecallTermIndices, bestPrecisionTermIndices, atoms, targetRecall=0.9, targetPrecision=0.9)
	# print(tree)
	andClauses = []
	for i in range(len(bestPrecisionTermIndices)):
		t = buildAndClause(adm, nPos, bestPrecisionTermIndices, atoms, 0.4, 0.4, startingAtomIndex=i)
		if t is not None:
			r, p = t.getRecallPrecision(adm, nPos)
			print(f'found {t.toString(atoms)}\trecall={r:.3f}, precision={p:.3f}')
		else:
			andClauses.append(t)

	print(f'{len(andClauses)} and clauses')






if __name__ == '__main__':
	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200

	buildQueryFromCorpora(
		poolSize,
		positiveCorpora=[r'D:\systematic-mapping\corpora\Contain Puzzle',
						 r'D:\systematic-mapping\corpora\Not contain Puzzle'],
		negativeCorpora=[r'B:\not in scope'],
	)
