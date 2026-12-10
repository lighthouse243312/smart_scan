import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// "Electric Blue" (design/chatgpt_design_bright.md): vivid cobalt on crisp white and ice-blue,
/// fresh lime for highlights. Shared by every screen through [AppTheme.light].
class AppColors {
  static const primary = Color(0xFF2457F5); // electric blue
  static const primaryDeep = Color(0xFF173CCB); // deep cobalt
  static const primarySoft = Color(0xFFE5EDFF);
  static const sky = Color(0xFF36C5F0);
  static const accent = Color(0xFFC5F36A); // fresh lime: always dark text on it
  static const onAccent = Color(0xFF172B08);
  static const accentSoft = Color(0xFFF1FCD9);
  static const background = Color(0xFFF6F8FC);
  static const surface = Color(0xFFFFFFFF);
  static const surfaceRaised = Color(0xFFEDF3FF);
  static const ink = Color(0xFF17233D);
  static const muted = Color(0xFF52617A);
  static const line = Color(0xFFDFE5EF);
  static const success = Color(0xFF087A45);
  static const warning = Color(0xFF8A5700);
  static const danger = Color(0xFFC6283D);

  /// The hero gradient: electric blue into deep cobalt.
  static const heroGradient = LinearGradient(
    begin: Alignment.topLeft,
    end: Alignment.bottomRight,
    colors: [Color(0xFF3A6BFF), primary, primaryDeep],
  );

  /// Soft shadow under hero cards and page previews.
  static List<BoxShadow> get liftShadow => [
        BoxShadow(color: ink.withValues(alpha: 0.08), blurRadius: 20, offset: const Offset(0, 6)),
      ];

  /// Shadow of floating, blue controls.
  static List<BoxShadow> get blueShadow => [
        BoxShadow(color: primary.withValues(alpha: 0.22), blurRadius: 20, offset: const Offset(0, 6)),
      ];
}

class AppTheme {
  static ThemeData get light {
    final scheme = ColorScheme.fromSeed(
      seedColor: AppColors.primary,
      brightness: Brightness.light,
    ).copyWith(
      primary: AppColors.primary,
      onPrimary: Colors.white,
      primaryContainer: AppColors.primarySoft,
      onPrimaryContainer: AppColors.primaryDeep,
      secondary: AppColors.sky,
      onSecondary: Colors.white,
      secondaryContainer: AppColors.surfaceRaised,
      onSecondaryContainer: AppColors.ink,
      tertiary: AppColors.accent,
      onTertiary: AppColors.onAccent,
      surface: AppColors.surface,
      onSurface: AppColors.ink,
      onSurfaceVariant: AppColors.muted,
      error: AppColors.danger,
      outline: AppColors.line,
      outlineVariant: AppColors.line,
    );
    // Be Vietnam Pro: clear Vietnamese diacritics; CJK falls back to the platform font
    final base = ThemeData(useMaterial3: true, colorScheme: scheme, fontFamily: GoogleFonts.beVietnamPro().fontFamily);
    final font = base.textTheme;
    final rounded = RoundedRectangleBorder(borderRadius: BorderRadius.circular(16));
    return base.copyWith(
      scaffoldBackgroundColor: AppColors.background,
      textTheme: font.copyWith(
        headlineMedium: font.headlineMedium?.copyWith(fontSize: 28, height: 36 / 28, fontWeight: FontWeight.w700, color: AppColors.ink, letterSpacing: -0.4),
        headlineSmall: font.headlineSmall?.copyWith(fontSize: 24, height: 32 / 24, fontWeight: FontWeight.w700, color: AppColors.ink, letterSpacing: -0.2),
        titleLarge: font.titleLarge?.copyWith(fontSize: 20, height: 28 / 20, fontWeight: FontWeight.w600, color: AppColors.ink),
        titleMedium: font.titleMedium?.copyWith(fontSize: 16, height: 24 / 16, fontWeight: FontWeight.w600, color: AppColors.ink),
        bodyLarge: font.bodyLarge?.copyWith(fontSize: 16, height: 24 / 16, color: AppColors.ink),
        bodyMedium: font.bodyMedium?.copyWith(fontSize: 14, height: 22 / 14, color: AppColors.ink),
        bodySmall: font.bodySmall?.copyWith(fontSize: 12.5, height: 18 / 12.5, color: AppColors.muted),
        labelLarge: font.labelLarge?.copyWith(fontSize: 14, fontWeight: FontWeight.w600),
        labelSmall: font.labelSmall?.copyWith(fontSize: 12, fontWeight: FontWeight.w600),
      ),
      appBarTheme: AppBarTheme(
        backgroundColor: AppColors.background,
        foregroundColor: AppColors.ink,
        elevation: 0,
        scrolledUnderElevation: 0,
        centerTitle: true,
        titleTextStyle: GoogleFonts.beVietnamPro(fontSize: 18, fontWeight: FontWeight.w700, color: AppColors.ink),
      ),
      cardTheme: CardThemeData(
        color: AppColors.surface,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(20),
          side: const BorderSide(color: AppColors.line),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          minimumSize: const Size.fromHeight(52),
          shape: rounded,
          textStyle: GoogleFonts.beVietnamPro(fontSize: 15, fontWeight: FontWeight.w600),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          minimumSize: const Size.fromHeight(52),
          shape: rounded,
          backgroundColor: AppColors.surface,
          side: const BorderSide(color: AppColors.line),
          foregroundColor: AppColors.ink,
          textStyle: GoogleFonts.beVietnamPro(fontSize: 15, fontWeight: FontWeight.w600),
        ),
      ),
      textButtonTheme: TextButtonThemeData(
        style: TextButton.styleFrom(
          foregroundColor: AppColors.primary,
          textStyle: GoogleFonts.beVietnamPro(fontSize: 14, fontWeight: FontWeight.w600),
        ),
      ),
      segmentedButtonTheme: SegmentedButtonThemeData(
        style: SegmentedButton.styleFrom(
          backgroundColor: AppColors.surface,
          selectedBackgroundColor: AppColors.primary,
          selectedForegroundColor: Colors.white,
          foregroundColor: AppColors.ink,
          side: const BorderSide(color: AppColors.line),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
        ),
      ),
      chipTheme: ChipThemeData(
        backgroundColor: AppColors.surface,
        selectedColor: AppColors.primary,
        side: const BorderSide(color: AppColors.line),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
        labelStyle: GoogleFonts.beVietnamPro(fontSize: 13, fontWeight: FontWeight.w600, color: AppColors.ink),
        secondaryLabelStyle: GoogleFonts.beVietnamPro(fontSize: 13, fontWeight: FontWeight.w600, color: Colors.white),
        iconTheme: const IconThemeData(color: AppColors.muted, size: 18),
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: AppColors.background,
        border: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: AppColors.line)),
        enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: AppColors.line)),
        focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: AppColors.primary, width: 1.5)),
      ),
      navigationBarTheme: NavigationBarThemeData(
        backgroundColor: AppColors.surface,
        indicatorColor: AppColors.primarySoft,
        surfaceTintColor: Colors.transparent,
        height: 68,
        labelTextStyle: WidgetStateProperty.resolveWith(
          (s) => GoogleFonts.beVietnamPro(
            fontSize: 12,
            fontWeight: FontWeight.w600,
            color: s.contains(WidgetState.selected) ? AppColors.primary : AppColors.muted,
          ),
        ),
        iconTheme: WidgetStateProperty.resolveWith(
          (s) => IconThemeData(color: s.contains(WidgetState.selected) ? AppColors.primary : AppColors.muted),
        ),
      ),
      bottomSheetTheme: const BottomSheetThemeData(
        backgroundColor: AppColors.surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(28))),
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: AppColors.surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      ),
      sliderTheme: const SliderThemeData(
        activeTrackColor: AppColors.primary,
        inactiveTrackColor: AppColors.primarySoft,
        thumbColor: AppColors.primary,
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: AppColors.ink,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      ),
      progressIndicatorTheme: const ProgressIndicatorThemeData(color: AppColors.primary),
      dividerTheme: const DividerThemeData(color: AppColors.line, space: 1),
    );
  }
}
