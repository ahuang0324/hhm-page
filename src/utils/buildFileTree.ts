export type FileNode = {
	type: 'file';
	name: string;
	slug: string;
	path: string;
};

export type FolderNode = {
	type: 'folder';
	name: string;
	path: string;
	children: TreeNode[];
};

export type TreeNode = FileNode | FolderNode;

export function buildFileTree(
	entries: { id: string; data: { title: string } }[]
): TreeNode[] {
	const root: FolderNode = { type: 'folder', name: 'root', path: '', children: [] };

	for (const entry of entries) {
		// entry.id looks like "AI/LLM/RAG/rag-intro.md"
		const withoutExt = entry.id.replace(/\.(md|mdx)$/, '');
		const parts = withoutExt.split('/');
		const fileName = parts[parts.length - 1];
		const folderParts = parts.slice(0, -1);

		let current = root;
		let cumulativePath = '';

		for (const part of folderParts) {
			cumulativePath = cumulativePath ? `${cumulativePath}/${part}` : part;
			let folder = current.children.find(
				(n): n is FolderNode => n.type === 'folder' && n.name === part
			);
			if (!folder) {
				folder = { type: 'folder', name: part, path: cumulativePath, children: [] };
				current.children.push(folder);
			}
			current = folder;
		}

		const filePath = folderParts.length > 0
			? `${cumulativePath}/${fileName}`
			: fileName;

		const fileNode: FileNode = {
			type: 'file',
			name: entry.data.title,
			slug: withoutExt,
			path: filePath,
		};
		current.children.push(fileNode);
	}

	sortTree(root.children);
	return root.children;
}

function sortTree(nodes: TreeNode[]): void {
	nodes.sort((a, b) => {
		if (a.type === 'folder' && b.type === 'file') return -1;
		if (a.type === 'file' && b.type === 'folder') return 1;
		return a.name.localeCompare(b.name, 'zh-CN');
	});
	for (const node of nodes) {
		if (node.type === 'folder') sortTree(node.children);
	}
}

export function getAncestorPaths(slug: string): string[] {
	const parts = slug.split('/');
	const paths: string[] = [];
	for (let i = 1; i < parts.length; i++) {
		paths.push(parts.slice(0, i).join('/'));
	}
	return paths;
}

export function buildBreadcrumbs(slug: string, title: string) {
	const parts = slug.split('/');
	const crumbs: { label: string; href: string | null }[] = [
		{ label: 'Home', href: '/' },
		{ label: 'Blog', href: '/blog' },
	];
	for (let i = 0; i < parts.length - 1; i++) {
		crumbs.push({ label: parts[i], href: null });
	}
	crumbs.push({ label: title, href: null });
	return crumbs;
}
