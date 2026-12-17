import itertools
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import ngram
import trees
import search_trees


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
	print('Loading corpus text')
	allDocs = []
	docCounts = []
	for folder in folders:
		corpus = ngram.loadDocuments(pathlib.Path(folder))
		allDocs.extend(' '.join(v) for v in corpus.values())
		docCounts.append(len(corpus))

	print('Encoding to matrix')
	# possible term: Game of 24
	vectorizer = CountVectorizer(ngram_range=(1, 3), binary=True, token_pattern=r'\w+')
	tdm = vectorizer.fit_transform(allDocs)
	allTerms = vectorizer.get_feature_names_out().tolist()
	# print(f'Raw terms from vectorizer: {len(allTerms)}')

	# Filter unwanted terms, then rebuild matrix with clean vocabulary
	terms = filterTerms(allTerms)
	# print(f'Terms after filtering: {len(terms)}')

	print('Shrinking')
	vocab = vectorizer.vocabulary_
	keepIndices = [vocab[t] for t in terms]
	tdm = tdm[:, keepIndices].toarray().astype(bool)

	return terms, tdm, docCounts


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
					t1 = 1
				else:
					t1 = search_trees.DocumentSearchFormula('AND', [t, at])

				r, p = at.getRecallPrecision(adm, nPos)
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


def buildQueryFromCorpora(poolSize, positiveCorpora=[], negativeCorpora=[]):
	"""
	Build a term-document matrix from all corpora, then rank terms by recall on positives.

	:param poolSize: number of top terms to return
	:param positiveCorpora: list of folder paths for positive documents
	:param negativeCorpora: list of folder paths for negative documents
	:return: terms, adm, nPos, termIndices
	"""
	terms, adm, docCounts = loadCorpus(positiveCorpora + negativeCorpora)
	print('atom-document matrix has been prepared.')
	# adm: the first index is row, the second index is column.
	nPos = sum(docCounts[:len(positiveCorpora)])
	# dst = search_trees.DocumentSearchAtom(87)
	# print(dst.search(adm))
	# print(dst.getRecallPrecision(adm, nPos))

	print(f'Atom-document matrix: {adm.shape} ({nPos} positive, {adm.shape[0] - nPos} negative docs)')

	if positiveCorpora:
		# Rank terms by recall on positive documents
		bestRecallTermIndices = search_trees.pickAtomsTopRecall(poolSize, adm, nPos)
	else:
		print('Positive corpora are missing. Dividing by 0 to get recall. Recall calculation is skipped.')
		bestRecallTermIndices = []

	if negativeCorpora:
		# Rank terms by precision (high positive hit rate, low negative hit rate)
		bestPrecisionTermIndices = search_trees.pickAtomsTopPrecision(poolSize, adm, nPos)
	else:
		print('Negative corpora are missing. precision reduces to TP/TP, which is always 1. Precision calculation is skipped.')
		bestPrecisionTermIndices = []

	tree = greedyBuild(adm, nPos, bestRecallTermIndices, bestPrecisionTermIndices, terms, targetRecall=0.9, targetPrecision=0.9)
	print(tree)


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
