/// The look a processed page gets (see ScanSession.filter). [native] is the name the native
/// whitening step takes; [original] skips it and keeps the page as captured.
enum PageFilter {
  original,
  bright,
  gray,
  bw;

  String get native => name;

  static PageFilter fromName(String? name) =>
      PageFilter.values.firstWhere((f) => f.name == name, orElse: () => PageFilter.bright);
}
