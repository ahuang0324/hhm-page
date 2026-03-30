import type { CollectionEntry } from 'astro:content';

export type BlogEntry = CollectionEntry<'blog'>;

export type BlogPostPreview = {
	slug: string;
	title: string;
	description: string;
	date: Date;
	tags: string[];
	cover?: string;
	folderPath: string;
	folderSegments: string[];
};

export type BlogFolderNode = {
	name: string;
	path: string;
	href: string;
	postCount: number;
	children: BlogNavNode[];
};

export type BlogFileNode = {
	type: 'file';
	name: string;
	slug: string;
	href: string;
	folderPath: string;
};

export type BlogNavFolderNode = BlogFolderNode & {
	type: 'folder';
};

export type BlogNavNode = BlogNavFolderNode | BlogFileNode;

export function getFolderPathFromSlug(slug: string): string {
	const segments = slug.split('/');
	return segments.slice(0, -1).join('/');
}

export function sortPostsByDateDesc(posts: BlogEntry[]): BlogEntry[] {
	return [...posts].sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}

export function toBlogPostPreview(post: BlogEntry): BlogPostPreview {
	const slug = post.id.replace(/\.(md|mdx)$/, '');
	const folderPath = getFolderPathFromSlug(slug);
	const folderSegments = folderPath ? folderPath.split('/') : [];

	return {
		slug,
		title: post.data.title,
		description: post.data.description,
		date: post.data.date,
		tags: post.data.tags,
		cover: post.data.cover,
		folderPath,
		folderSegments,
	};
}

export function buildBlogFolderTree(posts: BlogEntry[]): BlogNavFolderNode[] {
	const root: BlogNavFolderNode[] = [];

	for (const post of posts) {
		const preview = toBlogPostPreview(post);
		const { folderSegments, folderPath, slug, title } = preview;
		let currentPath = '';
		let currentFolder: BlogNavFolderNode | undefined;

		for (const segment of folderSegments) {
			currentPath = currentPath ? `${currentPath}/${segment}` : segment;
			const currentLevel = currentFolder
				? currentFolder.children.filter(
					(child): child is BlogNavFolderNode => child.type === 'folder'
				)
				: root;

			let node = currentLevel.find(
				(item): item is BlogNavFolderNode => item.type === 'folder' && item.path === currentPath
			);
			if (!node) {
				node = {
					type: 'folder',
					name: segment,
					path: currentPath,
					href: `/blog/category/${currentPath}`,
					postCount: 0,
					children: [],
				};
				if (currentFolder) {
					currentFolder.children.push(node);
				} else {
					root.push(node);
				}
			}

			node.postCount += 1;
			currentFolder = node;
		}

		const fileNode: BlogFileNode = {
			type: 'file',
			name: title,
			slug,
			href: `/blog/${slug}`,
			folderPath,
		};

		currentFolder?.children.push(fileNode);
	}

	sortFolderTree(root);
	return root;
}

export function flattenBlogFolders(nodes: BlogNavFolderNode[]): BlogNavFolderNode[] {
	return nodes.flatMap(node => [
		node,
		...flattenBlogFolders(
			node.children.filter((child): child is BlogNavFolderNode => child.type === 'folder')
		),
	]);
}

export function findFolderByPath(
	nodes: BlogNavFolderNode[],
	targetPath: string
): BlogNavFolderNode | undefined {
	for (const node of nodes) {
		if (node.path === targetPath) return node;
		const match = findFolderByPath(
			node.children.filter((child): child is BlogNavFolderNode => child.type === 'folder'),
			targetPath
		);
		if (match) return match;
	}

	return undefined;
}

export function filterPostsByFolder(posts: BlogEntry[], folderPath: string): BlogEntry[] {
	return posts.filter(post => {
		const { folderPath: postFolderPath } = toBlogPostPreview(post);
		return postFolderPath === folderPath || postFolderPath.startsWith(`${folderPath}/`);
	});
}

export function buildBreadcrumbs(slug: string, title: string) {
	const parts = slug.split('/');
	const crumbs: { label: string; href: string | null }[] = [
		{ label: 'Home', href: '/' },
		{ label: 'Blog', href: '/blog' },
	];

	let currentPath = '';
	for (let i = 0; i < parts.length - 1; i++) {
		currentPath = currentPath ? `${currentPath}/${parts[i]}` : parts[i];
		crumbs.push({
			label: parts[i],
			href: `/blog/category/${currentPath}`,
		});
	}

	crumbs.push({ label: title, href: null });
	return crumbs;
}

function sortFolderTree(nodes: BlogNavFolderNode[]): void {
	nodes.sort((a, b) => a.name.localeCompare(b.name, 'zh-CN'));
	for (const node of nodes) {
		node.children.sort((a, b) => {
			if (a.type === 'folder' && b.type === 'file') return -1;
			if (a.type === 'file' && b.type === 'folder') return 1;
			return a.name.localeCompare(b.name, 'zh-CN');
		});

		sortFolderTree(
			node.children.filter((child): child is BlogNavFolderNode => child.type === 'folder')
		);
	}
}
