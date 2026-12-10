import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../../core/theme/app_theme.dart';
import '../../l10n/app_localizations.dart';
import '../../services/firebase/firebase_setup.dart';
import '../capture/capture_screen.dart';
import '../../state/scan_session.dart';
import '../library/library_screen.dart';
import '../processing/processing_preview_screen.dart';

/// App frame: Scan / Documents tabs (an Account tab can join when sign-in exists). Each tab keeps its state when switching.
class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  /// Lets a tab switch to another (e.g. "See all" on Scan opens Documents).
  static void selectTab(BuildContext context, int index) =>
      context.findAncestorStateOfType<_HomeShellState>()?._select(index);

  static const scanTab = 0, documentsTab = 1;

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _index = 0;

  @override
  void initState() {
    super.initState();
    // notification permission prompt + FCM token + user log, once the UI is up
    WidgetsBinding.instance.addPostFrameCallback((_) => FirebaseSetup.start());
  }

  void _select(int i) => setState(() => _index = i);

  @override
  Widget build(BuildContext context) {
    final l = AppLocalizations.of(context);
    return Scaffold(
      body: IndexedStack(
        index: _index,
        children: const [CaptureScreen(), LibraryScreen()],
      ),
      // on Documents, a new scan is one tap away too
      floatingActionButton: _index == HomeShell.documentsTab
          ? FloatingActionButton.extended(
              backgroundColor: AppColors.primary,
              foregroundColor: Colors.white,
              onPressed: () async {
                final session = context.read<ScanSession>();
                if (session.isProcessing) return;
                final ok = await session.capture();
                if (ok && context.mounted) {
                  Navigator.of(context).push(MaterialPageRoute(builder: (_) => const ProcessingPreviewScreen()));
                }
              },
              icon: const Icon(Icons.photo_camera_rounded),
              label: Text(l.tabScan),
            )
          : null,
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: _select,
        destinations: [
          NavigationDestination(
            icon: const Icon(Icons.document_scanner_outlined),
            selectedIcon: const Icon(Icons.document_scanner_rounded),
            label: l.tabScan,
          ),
          NavigationDestination(
            icon: const Icon(Icons.folder_outlined),
            selectedIcon: const Icon(Icons.folder_rounded),
            label: l.tabDocuments,
          ),
        ],
      ),
    );
  }
}
