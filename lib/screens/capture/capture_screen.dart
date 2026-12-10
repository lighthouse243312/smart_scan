import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../core/theme/app_theme.dart';
import '../../l10n/app_localizations.dart';
import '../../state/document_library.dart';
import '../library/library_screen.dart';
import '../shell/home_shell.dart';
import '../../state/scan_session.dart';
import '../processing/processing_preview_screen.dart';
import '../../widgets/language_button.dart';

/// Home: a blue hero with the main action (scan with the camera), the two other sources side by
/// side under it, then the recent documents.
class CaptureScreen extends StatelessWidget {
  const CaptureScreen({super.key});

  Future<void> _start(BuildContext context, Future<bool> Function() action) async {
    final ok = await action();
    if (ok && context.mounted) {
      Navigator.of(context).push(MaterialPageRoute(builder: (_) => const ProcessingPreviewScreen()));
    }
  }

  @override
  Widget build(BuildContext context) {
    final session = context.watch<ScanSession>();
    final text = Theme.of(context).textTheme;
    final l = AppLocalizations.of(context);
    final recent = context.watch<DocumentLibrary>().documents.take(6).toList();
    return Scaffold(
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 16, 20, 24),
          children: [
            Row(
              children: [
                Container(
                  width: 40,
                  height: 40,
                  decoration: BoxDecoration(gradient: AppColors.heroGradient, borderRadius: BorderRadius.circular(12)),
                  child: const Icon(Icons.document_scanner_rounded, color: Colors.white, size: 22),
                ),
                const SizedBox(width: 10),
                Text(l.appTitle, style: text.titleLarge),
                const Spacer(),
                const LanguageButton(),
              ],
            ),
            const SizedBox(height: 20),
            _Hero(
              busy: session.isProcessing,
              onScan: () => _start(context, session.capture),
            ),
            const SizedBox(height: 14),
            IntrinsicHeight(
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Expanded(
                    child: _SourceTile(
                      icon: Icons.photo_library_rounded,
                      title: l.libraryTitle,
                      subtitle: l.librarySubtitle,
                      color: AppColors.sky,
                      busy: session.isProcessing,
                      onTap: () => _start(context, session.importImages),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: _SourceTile(
                      icon: Icons.picture_as_pdf_rounded,
                      title: l.pdfTitle,
                      subtitle: l.pdfSubtitle,
                      color: AppColors.danger,
                      busy: session.isProcessing,
                      onTap: () => _start(context, session.importPdf),
                    ),
                  ),
                ],
              ),
            ),
            if (session.lastError != null) ...[
              const SizedBox(height: 16),
              Text(session.lastError!, style: const TextStyle(color: AppColors.danger)),
            ],
            const SizedBox(height: 24),
            if (recent.isEmpty)
              _HowItWorks(l: l)
            else ...[
              Row(
                children: [
                  Expanded(child: Text(l.recentDocuments, style: text.titleLarge)),
                  TextButton(
                    onPressed: () => HomeShell.selectTab(context, HomeShell.documentsTab),
                    child: Text(l.seeAll),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              SizedBox(
                height: 210,
                child: ListView.separated(
                  scrollDirection: Axis.horizontal,
                  itemCount: recent.length,
                  separatorBuilder: (_, _) => const SizedBox(width: 12),
                  itemBuilder: (context, i) => SizedBox(width: 150, child: DocumentCard(doc: recent[i])),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

/// The blue card at the top: headline, what the app does, and the scan button.
class _Hero extends StatelessWidget {
  const _Hero({required this.busy, required this.onScan});

  final bool busy;
  final VoidCallback onScan;

  @override
  Widget build(BuildContext context) {
    final l = AppLocalizations.of(context);
    final text = Theme.of(context).textTheme;
    return Container(
      decoration: BoxDecoration(
        gradient: AppColors.heroGradient,
        borderRadius: BorderRadius.circular(24),
        boxShadow: AppColors.blueShadow,
      ),
      clipBehavior: Clip.antiAlias,
      child: Stack(
        children: [
          // decoration: a pale page with a lime sparkle, top right
          Positioned(
            right: -18,
            top: -10,
            child: Transform.rotate(
              angle: 0.18,
              child: Icon(Icons.description_rounded, size: 150, color: Colors.white.withValues(alpha: 0.12)),
            ),
          ),
          const Positioned(right: 22, top: 18, child: Icon(Icons.auto_awesome_rounded, color: AppColors.accent, size: 26)),
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 20, 20, 20),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                  decoration: BoxDecoration(color: Colors.white.withValues(alpha: 0.16), borderRadius: BorderRadius.circular(10)),
                  child: Text(l.heroTagline, style: text.labelSmall?.copyWith(color: Colors.white, letterSpacing: 0.3)),
                ),
                const SizedBox(height: 14),
                Padding(
                  padding: const EdgeInsets.only(right: 48),
                  child: Text(l.homeHeadline, style: text.headlineMedium?.copyWith(color: Colors.white)),
                ),
                const SizedBox(height: 8),
                Text(l.homeSubtitle, style: text.bodyMedium?.copyWith(color: Colors.white.withValues(alpha: 0.86))),
                const SizedBox(height: 18),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    style: FilledButton.styleFrom(
                      backgroundColor: Colors.white,
                      foregroundColor: AppColors.primary,
                      disabledBackgroundColor: Colors.white.withValues(alpha: 0.7),
                      minimumSize: const Size.fromHeight(56),
                    ),
                    onPressed: busy ? null : onScan,
                    icon: busy
                        ? const SizedBox(width: 20, height: 20, child: CircularProgressIndicator(strokeWidth: 2.4))
                        : const Icon(Icons.photo_camera_rounded),
                    label: Text(l.scanTitle),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// A secondary way in (photo library, PDF): coloured icon, title, one-line hint.
class _SourceTile extends StatelessWidget {
  const _SourceTile({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.color,
    required this.busy,
    required this.onTap,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final Color color;
  final bool busy;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Card(
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: busy ? null : onTap,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Container(
                width: 44,
                height: 44,
                decoration: BoxDecoration(color: color.withValues(alpha: 0.12), borderRadius: BorderRadius.circular(14)),
                child: Icon(icon, color: color, size: 24),
              ),
              const SizedBox(height: 12),
              Text(title, style: text.titleMedium?.copyWith(fontSize: 15)),
              const SizedBox(height: 2),
              Text(subtitle, maxLines: 2, overflow: TextOverflow.ellipsis, style: text.bodySmall),
            ],
          ),
        ),
      ),
    );
  }
}

/// Shown instead of the recent documents before the first scan: the three steps.
class _HowItWorks extends StatelessWidget {
  const _HowItWorks({required this.l});

  final AppLocalizations l;

  @override
  Widget build(BuildContext context) {
    final items = [
      (Icons.photo_camera_rounded, l.stepCapture, AppColors.primary),
      (Icons.wb_sunny_rounded, l.processTitle, AppColors.sky),
      (Icons.auto_fix_high_rounded, l.eraseHandwriting, AppColors.danger),
      (Icons.ios_share_rounded, l.exportTitle, AppColors.success),
    ];
    final text = Theme.of(context).textTheme;
    return Card(
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 8),
        child: Column(
          children: [
            for (final (i, item) in items.indexed)
              ListTile(
                leading: Container(
                  width: 40,
                  height: 40,
                  decoration: BoxDecoration(color: item.$3.withValues(alpha: 0.12), borderRadius: BorderRadius.circular(12)),
                  child: Icon(item.$1, color: item.$3, size: 22),
                ),
                title: Text(item.$2, style: text.titleMedium?.copyWith(fontSize: 15)),
                trailing: Text('${i + 1}', style: text.titleMedium?.copyWith(color: AppColors.line)),
              ),
          ],
        ),
      ),
    );
  }
}
