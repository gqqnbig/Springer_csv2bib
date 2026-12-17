import itertools
import typing


class QueryTree:
	def __init__(self, operator, children: list[str | typing.Self]):
		assert children is not None
		assert len(children) > 0
		self.children = children
		self.operator = operator

	def getLeaves(self):
		leaves = []
		for c in self.children:
			if isinstance(c, QueryTree):
				leaves.extend(c.getLeaves())
			else:
				leaves.append(c)
		return leaves

	def getHeight(self) -> int:
		h = 1
		for c in self.children:
			if isinstance(c, QueryTree):
				h2 = 1 + c.getHeight()
				if h2 > h:
					h = h2
		return h

	# def __str__(self) -> str:
	# 	s = ''
	# 	for i in range(len(self.children)):
	# 		if i > 0:
	# 			s += ' ' + self.operator + ' '
	#
	# 		if isinstance(self.children[i], QueryTree):
	# 			s += '(' + str(self.children[i]) + ')'
	# 		else:
	# 			s += str(self.children[i])
	# 	return s

	def matches(self, text: str):
		if self.operator.upper() == 'AND':
			return all(
				c.matches(text) if isinstance(c, QueryTree) else c in text
				for c in self.children
			)
		else:
			assert self.operator.upper() == 'OR'
			return any(
				c.matches(text) if isinstance(c, QueryTree) else c in text
				for c in self.children
			)

	def search(self, corpus: dict[typing.Any, str]):
		"""
		Search a corpus for the operator and operands.
		Return all matched keys.
		:param corpus: dict mapping k to lowercased text content
		:return:
		"""
		return [k for k, text in corpus.items() if self.matches(text)]


def enumerateDisjunctiveNormalForms(terms) -> list[QueryTree]:
	"""
	Generate DNF using all terms.
	
	:param terms: 
	:return: 
	"""
	trees = []
	possibleGroupEndings = list(range(len(terms)))
	for n in range(len(possibleGroupEndings)):
		for groupEndings in itertools.combinations(possibleGroupEndings[0:-1], n):
			nextStart = 0
			children = []
			for e in groupEndings + (possibleGroupEndings[-1],):
				if e == nextStart:
					children.append(terms[nextStart])
				else:
					# These items must be grouped by "AND"
					t = QueryTree('AND', terms[nextStart:e + 1])
					children.append(t)
				# print(t)
				nextStart = e + 1
			trees.append(QueryTree('OR', children))
	return trees


if __name__ == '__main__':
	t1 = QueryTree('and', [1, 2])
	print(t1)
	print('height:', t1.getHeight())

	t2 = QueryTree('or', [t1, 3])
	print(t2)
	print('height:', t2.getHeight())
	print('leaves:', t2.getLeaves())

	for t in enumerateDisjunctiveNormalForms("abcd"):
		print(t)
