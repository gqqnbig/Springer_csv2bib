import typing

import numpy as np
from plum import dispatch

import trees


def getRecall(tp, ap, zeroDivision=1):
	"""

	:param tp: true positives
	:param ap: actual positives
	:return:
	"""
	return tp / ap if ap > 0 else zeroDivision


def getPrecision(tp, dp, zeroDivision=1):
	"""

	:param tp: true positives
	:param dp: total predicted positives
	:return:
	"""
	return tp / dp if dp > 0 else zeroDivision


class DocumentSearchFormula(trees.QueryTree):
	"""
	A formula can be a complex formula connected by 'AND' or 'OR', or
	a simple atom.
	"""

	def __init__(self, operator, children: list[typing.Self]):
		if operator not in ['AND', 'OR', 'ATOM']:
			raise ValueError('Operator must be AND, OR, ATOM.')
		super().__init__(operator, children)

	@dispatch
	def search(self, corpus: np.ndarray):
		assert self.operator != 'ATOM'
		child_results = [child.search(corpus) for child in self.children]

		if self.operator == 'AND':
			return np.logical_and.reduce(child_results)

		return np.logical_or.reduce(child_results)

	def getRecallPrecision(self, corpus: np.ndarray, weights):
		if corpus.shape[0] < positiveDocs:
			raise ValueError(f'In the corpus matrix, the first {positiveDocs} rows must be positive documents, but the corpus only has {corpus.shape[0]} rows.')

		# search() returns the column corresponding to this atom across all documents.
		matches = self.search(corpus)
		truePositives = np.sum(matches[:positiveDocs])
		predictedPositives = np.sum(matches)

		return getRecall(truePositives, positiveDocs), getPrecision(truePositives, predictedPositives)

	def toString(self, terms):
		s = (' ' + self.operator + ' ').join([child.toString(terms) for child in self.children])
		if len(self.children) > 1:
			s = '(' + s + ')'
		return s

	def explain(self, corpus: np.ndarray, weights: np.ndarray, atoms, docNames: list = None):
		matches = self.search(corpus)
		mask = weights > 0
		truePositives = matches[mask] @ weights[mask]
		positiveDocs = weights[mask].sum()
		mask = weights < 0
		falsePositives = -(matches[mask] @ weights[mask])

		predictedPositives = truePositives + falsePositives

		r = getRecall(truePositives, positiveDocs)
		p = getPrecision(truePositives, predictedPositives)
		print(f'{self.toString(atoms)}\trecall={r:.3f}, precision={p:.3f}')

		print(f'Recall: among {positiveDocs} positive documents, this query can identify {positiveDocs * r :g} documents.')
		print(f'Precision: this query matches {matches.sum()} documents in total and wrongly matches {matches.sum() - truePositives} negative documents.')

		if docNames is not None:
			docNames = np.asarray(docNames)
			matchedPos = docNames[:positiveDocs][matches[:positiveDocs]]
			matchedNeg = docNames[positiveDocs:][matches[positiveDocs:]]

			# print(f'Matched positive files ({len(matchedPos)}):')
			# print('\n'.join(matchedPos.tolist()))
			print(f'Matched negative files ({len(matchedNeg)}):')
			print('\n'.join(matchedNeg.tolist()))


class DocumentSearchAtom(DocumentSearchFormula):
	def __init__(self, atomIndex: int):
		super().__init__('ATOM', [atomIndex])

	def search(self, corpus: np.ndarray):
		"""

		:param corpus: a document-term matrix returned from CountVectorizer().fit_transform().
						In DocumentSearchTree, corpus should be a document-atom matrix.
						An atom is an indivisible search string (although the string can be long).
		:return: the indexes of corpus
		"""
		assert corpus.dtype == bool
		return corpus[:, self.children[0]]

	def toString(self, atoms):
		return atoms[self.children[0]]
