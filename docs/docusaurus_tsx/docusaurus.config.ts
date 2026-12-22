import {themes as prismThemes} from 'prism-react-renderer';
import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';
import math from 'remark-math';
import rehypeKatex from 'rehype-katex';

const config: Config = {
  title: 'Eole',
  tagline: 'Open language modeling toolkit based on PyTorch.',
  favicon: 'img/eole-logo.ico',

  // Set the production url of your site here
  url: 'https://eole-nlp.github.io',
  // Set the /<baseUrl>/ pathname under which your site is served
  // For GitHub pages deployment, it is often '/<projectName>/'
  baseUrl: '/eole/',

  // GitHub pages deployment config.
  // If you aren't using GitHub pages, you don't need these.
  organizationName: 'eole-nlp', // Usually your GitHub org/user name.
  projectName: 'eole', // Usually your repo name.

  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',

  // Even if you don't use internationalization, you can use this field to set
  // useful metadata like html lang. For example, if your site is Chinese, you
  // may want to replace "en" with "zh-Hans".
  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  plugins: [
      // ['@docusaurus/plugin-content-pages', {}],
      ['@docusaurus/plugin-debug', {id: 'debug'}],
      [ require.resolve('docusaurus-lunr-search'), {
        languages: ['en',] // language codes
      }],
      function (context, options) {
        return {
          name: 'webpack-configuration-plugin',
          configureWebpack(config, isServer, utils) {
            return {
              resolve: {
                symlinks: false,
              }
            };
          }
        };
      },
  ],

  themes: ['@docusaurus/theme-mermaid'],

  markdown: {
    hooks: {onBrokenMarkdownLinks: 'throw'},
    mermaid: true,
    format: "md",
  },

  presets: [
    [
      'classic',
      {
        docs: {
          path: '../build/site-docs',
          sidebarPath: './sidebars.ts',
          remarkPlugins: [math],
          rehypePlugins: [rehypeKatex],
          // Please change this to your repo.
          // Remove this to remove the "edit this page" links.
          editUrl:
            'https://github.com/eole-nlp/eole/tree/main/docs',
        },
        blog: {
          showReadingTime: true,
          // Please change this to your repo.
          // Remove this to remove the "edit this page" links.
          editUrl:
            'https://github.com/eole-nlp/eole/tree/main/docs',
        },
        theme: {
          customCss: './src/css/custom.css',
        },
      } satisfies Preset.Options,
    ],
  ],

  themeConfig: {
    colorMode: {
      defaultMode: 'light',
      respectPrefersColorScheme: true,
    },
    navbar: {
      title: 'Eole',
      logo: {
        alt: '',
        src: 'img/eole-logo.png',
      },
      items: [
        {to: '/docs/quickstart', label: 'Quickstart', position: 'left'},
        {to: '/docs/workspace', label: 'Workspace', position: 'left'},
        {to: '/docs/recipes/', label: 'Recipes', position: 'left'},
        {type: 'docSidebar', sidebarId: 'apiSidebar', label: 'Reference', position: 'left'},
        {to: '/docs/contributing', label: 'Contribute', position: 'right'},
        {href: 'https://github.com/eole-nlp/eole', label: 'GitHub', position: 'right'},
      ],
    },
    footer: {
      links: [
        {
          title: 'Use Eole',
          items: [
            {label: 'Quickstart', to: '/docs/quickstart'},
            {label: 'Workspace', to: '/docs/workspace'},
            {label: 'Recipes', to: '/docs/recipes/'},
          ],
        },
        {
          title: 'Build with Eole',
          items: [
            {label: 'Contributor guide', to: '/docs/contributing'},
            {label: 'GitHub discussions', href: 'https://github.com/eole-nlp/eole/discussions'},
            {label: 'Source code', href: 'https://github.com/eole-nlp/eole'},
          ],
        },
      ],
      copyright: 'Eole is open source under the MIT license.',
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
