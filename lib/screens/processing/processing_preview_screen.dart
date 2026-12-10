import 'dart:io';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../core/models/page_filter.dart';
import '../../core/theme/app_theme.dart';
import '../../l10n/app_localizations.dart';
import '../../state/scan_session.dart';
import '../../widgets/page_strip.dart';
import '../../widgets/step_progress_indicator.dart';
import '../export/export_screen.dart';
import '../review/handwriting_review_screen.dart';

/// Step 2: whitening (shadows out, sharpened), page by page. From here the user either goes on to the
/// handwriting erase or exports straight away.
class ProcessingPreviewScreen extends StatefulWidget {
  const ProcessingPreviewScreen({super.key});

  @override
  State<ProcessingPreviewScreen> createState() => _ProcessingPreviewScreenState();
}

class _ProcessingPreviewScreenState extends State<ProcessingPreviewScreen> {
  bool _showOriginal = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _processIfNeeded());
  }

  void _processIfNeeded() {
    final session = context.read<ScanSession>();
    if (session.currentPage != null && session.needsProcessing(session.currentPage!) && !session.isProcessing) {
      session.processCurrentPage();
    }
  }

  Future<void> _addPages(ScanSession session) async {
    final l = AppLocalizations.of(context);
    final source = await showModalBottomSheet<Future<bool> Function()>(
      context: context,
      showDragHandle: true,
      builder: (context) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            ListTile(
              leading: const Icon(Icons.photo_camera_rounded, color: AppColors.primary),
              title: Text(l.addScanPage),
              onTap: () => Navigator.pop(context, session.capture),
            ),
            ListTile(
              leading: const Icon(Icons.photo_library_rounded, color: AppColors.primary),
              title: Text(l.addLibraryPage),
              onTap: () => Navigator.pop(context, session.importImages),
            ),
            ListTile(
              leading: const Icon(Icons.picture_as_pdf_rounded, color: AppColors.primary),
              title: Text(l.addPdfPage),
              onTap: () => Navigator.pop(context, session.importPdf),
            ),
            const SizedBox(height: 8),
          ],
        ),
      ),
    );
    if (source == null) return;
    final ok = await source();
    if (ok && mounted) _processIfNeeded();
  }

  Future<void> _confirmRemove(ScanSession session) async {
    final l = AppLocalizations.of(context);
    final count = session.pages.length;
    // With several pages, ask first whether to drop just this one or all of them.
    var all = false;
    if (count > 1) {
      final choice = await showModalBottomSheet<bool>(
        context: context,
        showDragHandle: true,
        builder: (context) => SafeArea(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              ListTile(
                leading: const Icon(Icons.delete_outline_rounded, color: AppColors.danger),
                title: Text(l.deleteThisPage),
                onTap: () => Navigator.pop(context, false),
              ),
              ListTile(
                leading: const Icon(Icons.delete_sweep_rounded, color: AppColors.danger),
                title: Text('${l.deleteAllPages} ($count)'),
                onTap: () => Navigator.pop(context, true),
              ),
              const SizedBox(height: 8),
            ],
          ),
        ),
      );
      if (choice == null || !mounted) return;
      all = choice;
    }
    final ok = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(all ? l.deleteAllPagesTitle(count) : l.deletePageTitle),
        content: Text(all ? l.deleteAllPagesBody : l.deletePageBody(session.currentPageIndex + 1)),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context, false), child: Text(l.cancel)),
          TextButton(onPressed: () => Navigator.pop(context, true), child: Text(l.delete)),
        ],
      ),
    );
    if (ok != true) return;
    if (all) {
      session.removeAllPages();
    } else {
      session.removePage(session.currentPageIndex);
    }
    if (session.pages.isEmpty && mounted) {
      Navigator.of(context).popUntil((r) => r.isFirst);
    } else {
      _processIfNeeded();
    }
  }

  @override
  Widget build(BuildContext context) {
    final session = context.watch<ScanSession>();
    final page = session.currentPage;
    final l = AppLocalizations.of(context);
    final busy = session.isProcessing || page == null;

    return Scaffold(
      appBar: AppBar(
        title: Text(session.pages.length > 1 ? l.pageOf(session.currentPageIndex + 1, session.pages.length) : l.processTitle),
      ),
      body: page == null
          ? const SizedBox.shrink()
          : Column(
              children: [
                const StepProgressIndicator(currentStep: ScanStep.processing),
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
                    child: Container(
                      decoration: BoxDecoration(
                        color: AppColors.surface,
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: AppColors.line),
                        boxShadow: AppColors.liftShadow,
                      ),
                      clipBehavior: Clip.antiAlias,
                      child: session.isProcessing
                          ? _Working(
                              label: switch (session.batchProgress) {
                                final b? => l.detectingPages(b.current, b.total),
                                null => l.processing,
                              },
                            )
                          : Stack(
                              children: [
                                Positioned.fill(
                                  child: InteractiveViewer(
                                    maxScale: 6,
                                    child: Center(
                                      child: Image.file(
                                        File(_showOriginal ? page.originalPath : page.displayPath),
                                        gaplessPlayback: true,
                                      ),
                                    ),
                                  ),
                                ),
                                // before / after: shows the page as captured while switched on
                                if (page.shadowRemovedPath != null && session.filter != PageFilter.original)
                                  Positioned(
                                    right: 10,
                                    top: 10,
                                    child: _CompareButton(
                                      label: _showOriginal ? l.original : l.processed,
                                      active: _showOriginal,
                                      onTap: () => setState(() => _showOriginal = !_showOriginal),
                                    ),
                                  ),
                              ],
                            ),
                    ),
                  ),
                ),
                if (session.lastError != null)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
                    child: Text(session.lastError!, style: const TextStyle(color: AppColors.danger)),
                  ),
                _FilterBar(
                  selected: session.filter,
                  onSelect: session.isProcessing ? null : session.setFilter,
                ),
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 4, 12, 0),
                  child: Row(
                    children: [
                      _ToolButton(
                        icon: Icons.rotate_left_rounded,
                        label: l.rotateLeft,
                        onTap: busy ? null : () => session.rotateCurrentPage(clockwise: false),
                      ),
                      _ToolButton(
                        icon: Icons.rotate_right_rounded,
                        label: l.rotateRight,
                        onTap: busy ? null : () => session.rotateCurrentPage(clockwise: true),
                      ),
                      _ToolButton(
                        icon: Icons.add_photo_alternate_outlined,
                        label: l.addPage,
                        onTap: busy ? null : () => _addPages(session),
                      ),
                      _ToolButton(
                        icon: Icons.delete_outline_rounded,
                        label: l.deletePage,
                        color: AppColors.danger,
                        onTap: busy ? null : () => _confirmRemove(session),
                      ),
                    ],
                  ),
                ),
                if (session.pages.length > 1) ...[
                  const SizedBox(height: 6),
                  PageStrip(
                    pages: session.pages,
                    selected: session.currentPageIndex,
                    onSelect: (i) {
                      session.selectPage(i);
                      _processIfNeeded();
                    },
                  ),
                ],
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 12, 16, 16),
                  child: SafeArea(
                    top: false,
                    child: Row(
                      children: [
                        Expanded(
                          flex: 2,
                          child: OutlinedButton.icon(
                            icon: const Icon(Icons.ios_share_rounded),
                            onPressed: session.isProcessing
                                ? null
                                : () async {
                                    await session.processRemainingPages();
                                    if (!context.mounted || session.lastError != null) return;
                                    session.goToExport();
                                    Navigator.of(context).pushReplacement(MaterialPageRoute(builder: (_) => const ExportScreen()));
                                  },
                            label: Text(l.exportNow, maxLines: 1, overflow: TextOverflow.ellipsis),
                          ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          flex: 3,
                          child: FilledButton.icon(
                            icon: const Icon(Icons.auto_fix_high_rounded),
                            onPressed: session.isProcessing || session.needsProcessing(page)
                                ? null
                                : () async {
                                    await session.detectHandwriting();
                                    if (context.mounted && session.lastError == null) {
                                      Navigator.of(context).pushReplacement(MaterialPageRoute(builder: (_) => const HandwritingReviewScreen()));
                                    }
                                  },
                            label: Text(l.eraseWritingShort, maxLines: 1, overflow: TextOverflow.ellipsis),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
    );
  }
}

/// A labelled tool under the page (rotate, add, delete).
class _ToolButton extends StatelessWidget {
  const _ToolButton({required this.icon, required this.label, required this.onTap, this.color = AppColors.ink});

  final IconData icon;
  final String label;
  final VoidCallback? onTap;
  final Color color;

  @override
  Widget build(BuildContext context) {
    final c = onTap == null ? AppColors.muted.withValues(alpha: 0.5) : color;
    return Expanded(
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(icon, color: c, size: 24),
              const SizedBox(height: 3),
              Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: Theme.of(context).textTheme.labelSmall?.copyWith(color: c, fontWeight: FontWeight.w500),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The before / after switch floating on the page preview.
class _CompareButton extends StatelessWidget {
  const _CompareButton({required this.label, required this.active, required this.onTap});

  final String label;
  final bool active;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: active ? AppColors.ink : AppColors.surface.withValues(alpha: 0.94),
      shape: StadiumBorder(side: BorderSide(color: active ? AppColors.ink : AppColors.line)),
      child: InkWell(
        customBorder: const StadiumBorder(),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.compare_rounded, size: 16, color: active ? Colors.white : AppColors.primary),
              const SizedBox(width: 6),
              Text(
                label,
                style: Theme.of(context).textTheme.labelSmall?.copyWith(color: active ? Colors.white : AppColors.ink),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The page looks to choose from: original, bright (default), grey, black and white.
class _FilterBar extends StatelessWidget {
  const _FilterBar({required this.selected, required this.onSelect});

  final PageFilter selected;
  final ValueChanged<PageFilter>? onSelect;

  @override
  Widget build(BuildContext context) {
    final l = AppLocalizations.of(context);
    final items = [
      (PageFilter.original, Icons.image_outlined, l.filterOriginal),
      (PageFilter.bright, Icons.wb_sunny_outlined, l.filterBright),
      (PageFilter.gray, Icons.gradient_rounded, l.filterGray),
      (PageFilter.bw, Icons.contrast_rounded, l.filterBw),
    ];
    return SizedBox(
      height: 48,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
        itemCount: items.length,
        separatorBuilder: (_, _) => const SizedBox(width: 8),
        itemBuilder: (context, i) {
          final (filter, icon, label) = items[i];
          final on = filter == selected;
          return ChoiceChip(
            avatar: Icon(icon, size: 18, color: on ? Colors.white : AppColors.muted),
            label: Text(label, style: TextStyle(color: on ? Colors.white : AppColors.ink)),
            showCheckmark: false,
            selected: filter == selected,
            onSelected: onSelect == null ? null : (_) => onSelect!(filter),
          );
        },
      ),
    );
  }
}

class _Working extends StatelessWidget {
  const _Working({required this.label});

  final String label;

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const SizedBox(width: 28, height: 28, child: CircularProgressIndicator(strokeWidth: 2.6)),
          const SizedBox(height: 14),
          Text(label, style: Theme.of(context).textTheme.bodySmall),
        ],
      ),
    );
  }
}
